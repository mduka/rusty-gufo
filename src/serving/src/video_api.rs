//! OpenAI-style `/v1/videos` over the MiniMax H3 job queue (Gufo v0.40.0's
//! `src/serving/api/video_api.cpp`): create from JSON or multipart forms,
//! decoded by `gufo-video-request` (Gufo's Rust decoder) with the model's
//! preset, output-format and keyframe checks here, status lookup, content
//! with single byte ranges, and deletion.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;

use gufo_core::json::Value;
use gufo_core::text::{Error, Result};
use gufo_video_request::{
    Failure, GufoVideoAccepted, Host, KEYFRAME_DATA_URL, KEYFRAME_NONE, KEYFRAME_UPLOAD, Outcome,
};

use crate::http::{HttpRequest, HttpResponse};
use crate::image_url::{ImageReadBudget, MAX_ENCODED_IMAGE_BYTES, read_image_url};
use crate::video_jobs::{VideoJobRequest, VideoJobResult, VideoJobService, VideoJobSnapshot};

pub const VIDEO_API_SCHEMA: &str = "gufo.video-api.v1";
const VIDEOS_PATH: &str = "/v1/videos";

fn dump(value: &Value) -> Vec<u8> {
    // Every value built here holds finite numbers only.
    value.dump().unwrap_or_default().into_bytes()
}

fn error(status: u16, reason: &str, message: &str, code: &str) -> HttpResponse {
    let root = Value::object().with(
        "error",
        Value::object()
            .with("message", message)
            .with("type", "invalid_request_error")
            .with("code", code),
    );
    HttpResponse::new(status, reason, dump(&root))
}

fn snapshot_value(snapshot: &VideoJobSnapshot) -> Value {
    let optional_time = |t: i64| if t > 0 { Value::from(t) } else { Value::Null };
    let error = if snapshot.error_code.is_empty() {
        Value::Null
    } else {
        Value::object()
            .with("code", snapshot.error_code.as_str())
            .with("message", snapshot.error_message.as_str())
    };
    Value::object()
        .with("id", snapshot.id.as_str())
        .with("object", "video")
        .with("schema", VIDEO_API_SCHEMA)
        .with("created_at", snapshot.created_at)
        .with("status", snapshot.status.name())
        .with("progress", snapshot.progress)
        .with("model", snapshot.model.as_str())
        .with("size", snapshot.size.as_str())
        .with("seconds", snapshot.seconds.as_str())
        .with("output_format", snapshot.output_format.as_str())
        .with("completed_at", optional_time(snapshot.completed_at))
        .with("expires_at", optional_time(snapshot.expires_at))
        .with("error", error)
}

fn snapshot_response(status: u16, reason: &str, snapshot: &VideoJobSnapshot) -> HttpResponse {
    let mut response = HttpResponse::new(status, reason, dump(&snapshot_value(snapshot)));
    response.log_details = format!(
        "job={} state={} model={} size={}",
        snapshot.id,
        snapshot.status.name(),
        snapshot.model,
        snapshot.size
    );
    response
}

/// What the video request decoder asks and reports (`VideoDecoder`).
struct VideoDecoder<'s> {
    service: &'s VideoJobService,
    request: VideoJobRequest,
    preset: String,
    duration_frames: i32,
    frames: Option<i32>,
    selected_frame: Option<i32>,
    first_source: u8,
    last_source: u8,
    first_url: Vec<u8>,
    last_url: Vec<u8>,
}

/// Accepted text: requests are text here, so bytes that are not UTF-8 (form
/// fields) become U+FFFD, where Gufo keeps them in a `std::string`.
fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

impl Host for VideoDecoder<'_> {
    fn normalize_model(&mut self, name: &[u8]) -> Outcome<bool> {
        // Model IDs are UTF-8; other bytes name no model and stay.
        let Ok(given) = std::str::from_utf8(name) else {
            return Ok(false);
        };
        let model = self.service.normalize_model(given);
        if model == given {
            return Ok(false);
        }
        // Normalization names the root model or keeps the name.
        if model == "minimax-h3" { Ok(true) } else { Err(Failure::Internal) }
    }

    fn duration_frames(&mut self, seconds: &[u8]) -> Outcome<std::result::Result<i32, Vec<u8>>> {
        Ok(match self.service.model() {
            Some(model) => model
                .resolve_duration_frames(&String::from_utf8_lossy(seconds))
                .map_err(|error| error.message().as_bytes().to_vec()),
            None => Err(b"video provider 'minimax-h3' not available".to_vec()),
        })
    }

    fn accept(&mut self, accepted: &GufoVideoAccepted<'_>) -> Outcome<()> {
        let request = &mut self.request;
        request.model = text(accepted.model);
        request.prompt = text(accepted.prompt);
        request.size = text(accepted.size);
        request.seconds = text(accepted.seconds);
        request.output_format = text(accepted.output_format);
        request.seed = accepted.seed;
        self.preset = text(accepted.preset);
        self.duration_frames = accepted.duration_frames;
        self.frames = (accepted.frames >= 0).then_some(accepted.frames);
        self.selected_frame = (accepted.selected_frame >= 0).then_some(accepted.selected_frame);
        // Uploads are copied once, into the request; data URLs load later.
        let keyframe = |source: u8, bytes: &[u8], upload: &mut Vec<u8>, url: &mut Vec<u8>| {
            if source == KEYFRAME_UPLOAD {
                *upload = bytes.to_vec();
            } else if source == KEYFRAME_DATA_URL {
                *url = bytes.to_vec();
            }
            source
        };
        self.first_source = keyframe(
            accepted.first_frame_source,
            accepted.first_frame,
            &mut request.first_frame_bytes,
            &mut self.first_url,
        );
        self.last_source = keyframe(
            accepted.last_frame_source,
            accepted.last_frame,
            &mut request.last_frame_bytes,
            &mut self.last_url,
        );
        Ok(())
    }
}

/// Loads and checks one keyframe anchor (Gufo issue #177): a multipart file
/// part or a base64 data URL, decodable as PNG, JPEG or WebP before
/// admission; the service stages the raw bytes in the job directory.
fn load_keyframe(field: &str, source: u8, url: &[u8], out: &mut Vec<u8>) -> Option<String> {
    if source == KEYFRAME_NONE {
        return None;
    }
    if source == KEYFRAME_DATA_URL {
        // Only inline data URLs: the endpoint never fetches remote imagery
        // on the client's behalf (the decoder passes `data:` URLs only).
        let mut budget = ImageReadBudget::default();
        let read = std::str::from_utf8(url)
            .map_err(|_| Error::invalid("invalid data URL"))
            .and_then(|url| read_image_url(url, &mut budget));
        match read {
            Ok(bytes) => *out = bytes,
            Err(_) => {
                out.clear();
                return Some(format!(
                    "'{field}' could not be read; provide an image data URL or file upload"
                ));
            }
        }
    } else if source != KEYFRAME_UPLOAD {
        return Some(format!("'{field}' must be a base64 image data URL or file upload"));
    }
    if out.is_empty() || out.len() > MAX_ENCODED_IMAGE_BYTES {
        return Some(format!("'{field}' is empty or exceeds the encoded image limit"));
    }
    match gufo_core::image::decode_image(out) {
        Ok(image) if image.width != 0 && image.height != 0 => None,
        _ => Some(format!("'{field}' is not a decodable PNG, JPEG, or WebP image")),
    }
}

/// `DecodeVideoRequest`: the job a `POST /v1/videos` body asks for, or the
/// response that refuses it; `Err` where Gufo throws.
pub fn decode_video_request(
    request: &HttpRequest,
    service: &VideoJobService,
) -> Result<std::result::Result<VideoJobRequest, HttpResponse>> {
    let content_type = request.header("content-type");
    let mut decoder = VideoDecoder {
        service,
        request: VideoJobRequest::default(),
        preset: String::new(),
        duration_frames: 0,
        frames: None,
        selected_frame: None,
        first_source: KEYFRAME_NONE,
        last_source: KEYFRAME_NONE,
        first_url: Vec::new(),
        last_url: Vec::new(),
    };
    // A panic is an internal failure, as Gufo's C boundary reports it.
    let body = &request.body;
    let status = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gufo_video_request::decode(content_type.as_bytes(), body, &mut decoder)
    }))
    .unwrap_or(Err(Failure::Internal));
    match status {
        Ok(()) => {}
        Err(Failure::Rejected(status @ (400 | 415), code, message)) => {
            let reason = if status == 415 { "Unsupported Media Type" } else { "Bad Request" };
            let message = String::from_utf8_lossy(&message);
            return Ok(Err(error(status as u16, reason, &message, code)));
        }
        Err(Failure::Rejected(..)) => {
            return Err(Error::logic("video decoder rejected with a status it does not answer"));
        }
        // libstdc++'s `std::bad_alloc::what()`.
        Err(Failure::NoMemory) => return Err(Error::runtime("std::bad_alloc")),
        Err(Failure::MultipartInternal) => {
            return Err(Error::runtime("Rust multipart parser failed internally"));
        }
        Err(Failure::Stopped | Failure::Internal) => {
            return Err(Error::logic("video request decoder failed"));
        }
    }
    let unavailable = || "video provider 'minimax-h3' not available".to_owned();
    let model = service.model();
    let resolved = match model {
        Some(model) => model.resolve_preset(&decoder.preset).map_err(|e| e.message().to_owned()),
        None => Err(unavailable()),
    };
    let mut parameters = match resolved {
        Ok(parameters) => parameters,
        Err(message) => return Ok(Err(error(400, "Bad Request", &message, "invalid_preset"))),
    };
    let job = &mut decoder.request;
    parameters.frames = decoder.frames.unwrap_or(decoder.duration_frames);
    match job.output_format.as_str() {
        "ppm" => {
            if parameters.preset != "development-256" || job.size != "256x256" {
                return Ok(Err(error(
                    400,
                    "Bad Request",
                    "PPM output requires preset 'dev' and size '256x256'",
                    "invalid_output_format",
                )));
            }
            parameters.selected_frames =
                vec![decoder.selected_frame.unwrap_or(parameters.frames / 2)];
        }
        "mp4" => {
            if !parameters.mux || decoder.selected_frame.is_some() {
                return Ok(Err(error(
                    400,
                    "Bad Request",
                    "MP4 output requires a supported preset, duration, and resolution combination",
                    "invalid_output_format",
                )));
            }
        }
        _ => {
            return Ok(Err(error(
                400,
                "Bad Request",
                "'gufo.output_format' must be 'mp4' or 'ppm'",
                "invalid_output_format",
            )));
        }
    }
    let validated = match model {
        Some(model) => model.validate_parameters(&parameters).map_err(|e| e.message().to_owned()),
        None => Err(unavailable()),
    };
    if let Err(message) = validated {
        return Ok(Err(error(400, "Bad Request", &message, "invalid_frames")));
    }
    if parameters.frames != decoder.duration_frames {
        return Ok(Err(error(
            400,
            "Bad Request",
            "'gufo.frames' must match the aligned 'seconds' duration",
            "invalid_frames",
        )));
    }
    let first_error = load_keyframe(
        "first_frame",
        decoder.first_source,
        &decoder.first_url,
        &mut job.first_frame_bytes,
    );
    let last_error = load_keyframe(
        "last_frame",
        decoder.last_source,
        &decoder.last_url,
        &mut job.last_frame_bytes,
    );
    if let Some(message) = first_error.or(last_error) {
        return Ok(Err(error(400, "Bad Request", &message, "invalid_frame_image")));
    }
    job.parameters = parameters;
    Ok(Ok(std::mem::take(job)))
}

fn create_video(request: &HttpRequest, service: &VideoJobService) -> Result<HttpResponse> {
    let job = match decode_video_request(request, service)? {
        Ok(job) => job,
        Err(rejection) => return Ok(rejection),
    };
    let created = service.create(&job);
    if created.result == VideoJobResult::QueueFull {
        return Ok(error(429, "Too Many Requests", &created.error, "video_queue_full")
            .with_header("Retry-After", "1"));
    }
    let job = match (&created.result, &created.job) {
        (VideoJobResult::Ok, Some(job)) => job,
        _ => {
            let unavailable = created.result == VideoJobResult::IoError;
            return Ok(error(
                if unavailable { 503 } else { 400 },
                if unavailable { "Service Unavailable" } else { "Bad Request" },
                &created.error,
                if unavailable { "video_service_unavailable" } else { "invalid_video_request" },
            ));
        }
    };
    Ok(snapshot_response(202, "Accepted", job)
        .with_header("Location", format!("/v1/videos/{}", job.id)))
}

fn lookup_video(id: &str, service: &VideoJobService) -> HttpResponse {
    let lookup = service.get(id);
    match (&lookup.result, &lookup.job) {
        (VideoJobResult::Ok, Some(job)) => snapshot_response(200, "OK", job),
        _ => error(404, "Not Found", "video job not found", "video_not_found"),
    }
}

fn parse_unsigned(text: &str) -> Option<u64> {
    if text.is_empty() || !text.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// `ParseRange`: one `bytes=first-last` or `bytes=-suffix` range.
fn parse_range(header: &str, bytes: u64) -> Option<(u64, u64)> {
    let value = header.strip_prefix("bytes=")?;
    if bytes == 0 || value.contains(',') {
        return None;
    }
    let (first_text, last_text) = value.split_once('-')?;
    if first_text.is_empty() {
        let suffix = parse_unsigned(last_text).filter(|&s| s != 0)?.min(bytes);
        return Some((bytes - suffix, bytes - 1));
    }
    let first = parse_unsigned(first_text).filter(|&f| f < bytes)?;
    let last = if last_text.is_empty() {
        bytes - 1
    } else {
        parse_unsigned(last_text).filter(|&l| l >= first)?
    };
    Some((first, last.min(bytes - 1)))
}

fn read_range(path: &std::path::Path, first: u64, count: u64) -> Option<Vec<u8>> {
    let mut file = File::open(path).ok()?;
    file.seek(SeekFrom::Start(first)).ok()?;
    let mut body = vec![0; usize::try_from(count).ok()?];
    file.read_exact(&mut body).ok()?;
    Some(body)
}

fn video_content(id: &str, request: &HttpRequest, service: &VideoJobService) -> HttpResponse {
    let result = service.content(id);
    let content = match (result.result, result.content) {
        (VideoJobResult::NotFound, _) => {
            return error(404, "Not Found", "video job not found", "video_not_found");
        }
        (VideoJobResult::NotReady, _) => {
            return error(409, "Conflict", "video content is not ready", "video_not_ready");
        }
        (VideoJobResult::Ok, Some(content)) => content,
        _ => {
            return error(
                503,
                "Service Unavailable",
                "video content is unavailable",
                "video_content_unavailable",
            );
        }
    };
    let range_header = request.header("range");
    let mut range = (0, content.bytes.saturating_sub(1));
    let mut partial = false;
    if !range_header.is_empty() {
        match parse_range(&range_header, content.bytes) {
            Some(parsed) => {
                range = parsed;
                partial = true;
            }
            None => {
                return error(416, "Range Not Satisfiable", "invalid byte range", "invalid_range")
                    .with_header("Content-Range", format!("bytes */{}", content.bytes))
                    .with_header("Accept-Ranges", "bytes");
            }
        }
    }
    let count = if content.bytes == 0 { 0 } else { range.1 - range.0 + 1 };
    let Some(body) = read_range(&content.path, range.0, count) else {
        return error(
            503,
            "Service Unavailable",
            "video content is unavailable",
            "video_content_unavailable",
        );
    };
    let extension = if content.media_type == "video/mp4" { ".mp4\"" } else { ".ppm\"" };
    let mut response = HttpResponse::new(
        if partial { 206 } else { 200 },
        if partial { "Partial Content" } else { "OK" },
        body,
    )
    .with_header("Content-Type", content.media_type.as_str())
    .with_header("Accept-Ranges", "bytes")
    .with_header("Content-Disposition", format!("attachment; filename=\"{id}{extension}"));
    if partial {
        response = response.with_header(
            "Content-Range",
            format!("bytes {}-{}/{}", range.0, range.1, content.bytes),
        );
    }
    response
}

fn delete_video(id: &str, service: &VideoJobService) -> HttpResponse {
    let deleted = service.delete(id);
    match (&deleted.result, &deleted.job) {
        (VideoJobResult::Ok, Some(job)) => HttpResponse::new(
            200,
            "OK",
            dump(
                &Value::object()
                    .with("id", job.id.as_str())
                    .with("object", "video.deleted")
                    .with("deleted", true),
            ),
        ),
        _ => error(404, "Not Found", "video job not found", "video_not_found"),
    }
}

/// `(id, content)` of `/v1/videos/<id>[/content]`.
fn parse_video_path(path: &str) -> Option<(&str, bool)> {
    let mut remainder = path.strip_prefix("/v1/videos/")?;
    let mut content = false;
    if let Some(stripped) = remainder.strip_suffix("/content") {
        remainder = stripped;
        content = true;
    }
    if remainder.is_empty() || remainder.contains('/') {
        return None;
    }
    Some((remainder, content))
}

pub fn is_video_api_path(path: &str) -> bool {
    path == VIDEOS_PATH || path.starts_with("/v1/videos/")
}

pub fn handle_video_api_request(
    request: &HttpRequest,
    service: &Arc<VideoJobService>,
) -> Result<HttpResponse> {
    let method_not_allowed =
        || error(405, "Method Not Allowed", "method is not allowed", "method_not_allowed");
    if request.path == VIDEOS_PATH {
        return if request.method == "POST" {
            create_video(request, service)
        } else {
            Ok(method_not_allowed())
        };
    }
    let Some((id, content)) = parse_video_path(&request.path) else {
        return Ok(error(404, "Not Found", "video job not found", "video_not_found"));
    };
    Ok(match (content, request.method.as_str()) {
        (true, "GET") => video_content(id, request, service),
        (false, "GET") => lookup_video(id, service),
        (false, "DELETE") => delete_video(id, service),
        _ => method_not_allowed(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges() {
        assert_eq!(parse_range("bytes=0-4", 14), Some((0, 4)));
        assert_eq!(parse_range("bytes=-3", 14), Some((11, 13)));
        assert_eq!(parse_range("bytes=10-", 14), Some((10, 13)));
        assert_eq!(parse_range("bytes=5-100", 14), Some((5, 13)));
        for invalid in
            ["bytes=99-100", "bytes=4-2", "bytes=0-1,3-4", "bytes=-0", "items=0-1", "bytes=+1-2"]
        {
            assert_eq!(parse_range(invalid, 14), None, "{invalid}");
        }
    }
}
