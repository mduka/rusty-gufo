//! A frozen copy of the video handler before the Rust video request decoder
//! (Gufo v0.40.0's tests/serving/api/video_api_reference.cpp, the C++
//! `video_api.cpp` it replaced, here src/serving/src/video_api.rs before
//! gufo-video-request brought up to that copy: keyframe file parts kept as
//! bytes, model names normalized by the service, only `input_reference` and
//! `references` refused, keyframes loaded and checked before admission),
//! which `video_request` compares against. Its [`VideoJobService`] records
//! the request `create` gets and admits none, so no job or storage is
//! touched; lookups, content and deletion find no job, as the C++ copy's
//! stubs answer, so those routes answer 404 here without the range code.
//! Request text is a Rust `String`, so form bytes that are not UTF-8 become
//! U+FFFD on both paths where C++ keeps the bytes. Remove it once
//! expected-result tests replace the comparison.

use std::cell::RefCell;
use std::collections::BTreeMap;

use gufo_core::json::Value;
use gufo_core::text::{Error, Result};
use gufo_ext_video::{VideoModel, VideoParameters};
use gufo_serve::http::{HttpRequest, HttpResponse};
use gufo_serve::image_url::{ImageReadBudget, MAX_ENCODED_IMAGE_BYTES, read_image_url};
use gufo_serve::multipart::{self, Failure, Limits};
use gufo_serve::video_jobs::{self, VideoJobRequest};

const VIDEOS_PATH: &str = "/v1/videos";
const MAXIMUM_EXACT_JSON_INTEGER: f64 = 9_007_199_254_740_991.0;
const MAXIMUM_MULTIPART_FIELDS: usize = 16;

/// Found by the copy's lookups; names resolve as the real service resolves
/// them, and the model is the real service's.
pub struct VideoJobService<'a> {
    real: &'a video_jobs::VideoJobService,
    pub created: RefCell<Option<VideoJobRequest>>,
}

impl<'a> VideoJobService<'a> {
    pub fn new(real: &'a video_jobs::VideoJobService) -> Self {
        Self { real, created: RefCell::new(None) }
    }

    fn normalize_model(&self, name: &str) -> String {
        self.real.normalize_model(name)
    }

    fn model(&self) -> Option<&dyn VideoModel> {
        self.real.model()
    }

    /// Records the request and admits none (`kQueueFull`, "recorded").
    fn create(&self, request: VideoJobRequest) -> String {
        *self.created.borrow_mut() = Some(request);
        "recorded".into()
    }
}

fn resolve_duration_frames(
    service: &VideoJobService<'_>,
    seconds: &str,
) -> std::result::Result<i32, String> {
    match service.model() {
        Some(model) => model.resolve_duration_frames(seconds).map_err(|e| e.message().to_owned()),
        None => Err("video provider 'minimax-h3' not available".into()),
    }
}

fn resolve_generation_preset(
    service: &VideoJobService<'_>,
    preset: &str,
) -> std::result::Result<VideoParameters, String> {
    match service.model() {
        Some(model) => model.resolve_preset(preset).map_err(|e| e.message().to_owned()),
        None => Err("video provider 'minimax-h3' not available".into()),
    }
}

fn validate_generation_parameters(
    service: &VideoJobService<'_>,
    parameters: &VideoParameters,
) -> std::result::Result<(), String> {
    match service.model() {
        Some(model) => model.validate_parameters(parameters).map_err(|e| e.message().to_owned()),
        None => Err("video provider 'minimax-h3' not available".into()),
    }
}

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

fn has_only_members(value: &Value, allowed: &[&str]) -> bool {
    value.members().iter().all(|(key, _)| allowed.contains(&key.as_str()))
}

fn media_type(content_type: &str) -> &str {
    let media = match content_type.find(';') {
        Some(semicolon) => &content_type[..semicolon],
        None => content_type,
    };
    media.trim_matches(|c: char| c.is_ascii() && (c.is_ascii_whitespace() || c == '\x0b'))
}

/// What `parse_multipart_body` read.
enum Form {
    /// The body is not `multipart/form-data`: the JSON path reads it.
    NotFormData,
    /// The form's fields as a JSON object.
    Fields(Value),
    /// A malformed form, with the message of its 400.
    Invalid(String),
}

/// `ParseMultipartBody`: text fields become strings, file fields empty
/// strings, a text `gufo` field its JSON object, and keyframe file parts
/// keep their bytes in `binary_fields` (their member is an empty string
/// that marks presence). `Err` only when the parser cannot allocate.
fn parse_multipart_body(
    request: &HttpRequest,
    binary_fields: &mut BTreeMap<String, Vec<u8>>,
) -> Result<Form> {
    let mut result = Value::object();
    let mut error = String::new();
    let form = multipart::parse(
        &request.header("content-type"),
        &request.body,
        Limits { max_fields: MAXIMUM_MULTIPART_FIELDS, unique_names: true },
        &mut |field| {
            if field.name == "gufo" && !field.has_filename {
                match gufo_core::json::parse(field.content) {
                    Ok(extension) if extension.is_object() => result.set(&field.name, extension),
                    Ok(_) => {
                        error = "multipart 'gufo' field must contain a JSON object".into();
                        return false;
                    }
                    Err(_) => {
                        error = "multipart 'gufo' field must contain valid JSON".into();
                        return false;
                    }
                }
            } else if field.has_filename
                && (field.name == "first_frame" || field.name == "last_frame")
            {
                binary_fields.insert(field.name.clone(), field.content.to_vec());
                result.set(&field.name, "");
            } else if field.has_filename {
                result.set(&field.name, "");
            } else {
                result.set(&field.name, String::from_utf8_lossy(field.content).into_owned());
            }
            true
        },
    );
    Ok(match form {
        Ok(()) => Form::Fields(result),
        Err(Failure::NotFormData) => Form::NotFormData,
        Err(Failure::Stopped) => Form::Invalid(error),
        Err(Failure::Boundary) => {
            Form::Invalid("multipart video request has an invalid boundary".into())
        }
        Err(Failure::TooManyFields) => {
            Form::Invalid("multipart video request contains too many fields".into())
        }
        Err(Failure::Duplicate(_)) => {
            Form::Invalid("multipart video request repeats a field".into())
        }
        Err(Failure::Malformed(message)) => Form::Invalid(message.into()),
        Err(Failure::NoMemory) => {
            return Err(Error::runtime("Rust multipart parser failed internally"));
        }
    })
}

fn json_unsigned(value: Option<&Value>) -> Option<u64> {
    let value = value?;
    if !value.is_number() {
        return None;
    }
    let number = value.as_double(-1.0);
    if !number.is_finite()
        || number < 0.0
        || number > MAXIMUM_EXACT_JSON_INTEGER
        || number.floor() != number
    {
        return None;
    }
    Some(number as u64)
}

fn json_frame(value: Option<&Value>) -> Option<i32> {
    json_unsigned(value).and_then(|n| i32::try_from(n).ok())
}

fn is_unsupported_conditioning(body: &Value) -> bool {
    ["input_reference", "references"].iter().any(|key| body.contains(key))
}

fn create_video(request: &HttpRequest, service: &VideoJobService<'_>) -> Result<HttpResponse> {
    let mut binary_fields = BTreeMap::new();
    let body = match parse_multipart_body(request, &mut binary_fields)? {
        Form::Fields(body) => body,
        Form::Invalid(message) => {
            return Ok(error(400, "Bad Request", &message, "invalid_multipart_form"));
        }
        Form::NotFormData => {
            let content_type = request.header("content-type");
            if !content_type.is_empty()
                && !media_type(&content_type).eq_ignore_ascii_case("application/json")
            {
                return Ok(error(
                    415,
                    "Unsupported Media Type",
                    "video requests must use application/json or multipart/form-data",
                    "unsupported_media_type",
                ));
            }
            match gufo_core::json::parse(&request.body) {
                Ok(body) => body,
                Err(_) => {
                    return Ok(error(
                        400,
                        "Bad Request",
                        "request body must be valid JSON",
                        "parse_error",
                    ));
                }
            }
        }
    };
    Ok(create_video_job(body, &binary_fields, service))
}

/// Loads one keyframe anchor: a file part's bytes or a base64 image data
/// URL, decodable as PNG, JPEG or WebP.
fn load_keyframe(
    body: &Value,
    binary_fields: &BTreeMap<String, Vec<u8>>,
    field: &str,
    out: &mut Vec<u8>,
) -> Option<String> {
    let value = body.find(field)?;
    if let Some(uploaded) = binary_fields.get(field) {
        out.clone_from(uploaded);
    } else if value.is_string() && value.str().starts_with("data:") {
        // Only inline data URLs: the video endpoint never fetches remote
        // imagery on the client's behalf.
        let mut budget = ImageReadBudget::default();
        match read_image_url(value.str(), &mut budget) {
            Ok(bytes) => *out = bytes,
            Err(_) => {
                out.clear();
                return Some(format!(
                    "'{field}' could not be read; provide an image data URL or file upload"
                ));
            }
        }
    } else {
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

/// The job a request body asks for, or why it is refused.
fn create_video_job(
    body: Value,
    binary_fields: &BTreeMap<String, Vec<u8>>,
    service: &VideoJobService<'_>,
) -> HttpResponse {
    if !body.is_object() {
        return error(400, "Bad Request", "request body must be a JSON object", "invalid_body");
    }
    // Unknown members are ignored, as in the other OpenAI-compatible
    // servers; known conditioning fields are refused rather than silently
    // dropped.
    if is_unsupported_conditioning(&body) {
        return error(
            400,
            "Bad Request",
            "ordered-reference conditioning is not supported",
            "unsupported_input_reference",
        );
    }
    let (model_value, prompt_value, size_value) =
        (body.find("model"), body.find("prompt"), body.find("size"));
    if !model_value.is_some_and(Value::is_string)
        || !prompt_value.is_some_and(Value::is_string)
        || size_value.is_some_and(|s| !s.is_string())
    {
        return error(
            400,
            "Bad Request",
            "'model', 'prompt', and optional 'size' must be strings",
            "invalid_parameter_type",
        );
    }
    // Alias names behave as the root model; preset-selecting variant names
    // stay canonical (#957).
    let model = service.normalize_model(&body.member_str("model", ""));
    let prompt = body.member_str("prompt", "");
    let size = body.member_str("size", "512x512");
    let seconds = match body.find("seconds") {
        Some(Value::String(s)) => s.clone(),
        Some(value @ Value::Number(..)) => value.dump().unwrap_or_default(),
        _ => String::new(),
    };
    if model.is_empty() || prompt.is_empty() || seconds.is_empty() {
        return error(
            400,
            "Bad Request",
            "'model', 'prompt', and 'seconds' are required",
            "missing_required_parameter",
        );
    }
    let duration_frames = match resolve_duration_frames(service, &seconds) {
        Ok(frames) => frames,
        Err(message) => return error(400, "Bad Request", &message, "invalid_seconds"),
    };
    let mut preset = if size == "1344x768" { "exact-1344x768" } else { "exact" }.to_owned();
    let model_preset = match model.as_str() {
        "minimax-h3-exact" => "exact",
        "minimax-h3-fast" => "fast",
        "minimax-h3-aggressive" => "aggressive",
        "minimax-h3-dev" => "dev",
        "minimax-h3-fullres" => "exact-1344x768",
        "minimax-h3" => "",
        _ => {
            return error(400, "Bad Request", "unsupported video model", "invalid_model");
        }
    };
    if !model_preset.is_empty() {
        preset = model_preset.to_owned();
    }
    let mut output_format = "mp4".to_owned();
    let mut seed = 42;
    let mut frames = None;
    let mut selected_frame = None;
    let mut preset_explicit = false;
    if let Some(extension) = body.find("gufo") {
        if !extension.is_object()
            || !has_only_members(
                extension,
                &["preset", "seed", "frames", "output_format", "selected_frame"],
            )
        {
            return error(
                400,
                "Bad Request",
                "'gufo' must contain only supported video options",
                "invalid_strix_options",
            );
        }
        if let Some(value) = extension.find("preset") {
            if !value.is_string() {
                return error(
                    400,
                    "Bad Request",
                    "'gufo.preset' must be a string",
                    "invalid_preset",
                );
            }
            preset = value.str().to_owned();
            preset_explicit = true;
        }
        if extension.find("output_format").is_some_and(|v| !v.is_string()) {
            return error(
                400,
                "Bad Request",
                "'gufo.output_format' must be a string",
                "invalid_output_format",
            );
        }
        output_format = extension.member_str("output_format", &output_format);
        if extension.contains("seed") {
            match json_unsigned(extension.find("seed")) {
                Some(parsed) => seed = parsed,
                None => {
                    return error(
                        400,
                        "Bad Request",
                        "'gufo.seed' must be a non-negative exact integer",
                        "invalid_seed",
                    );
                }
            }
        }
        if extension.contains("frames") {
            frames = json_frame(extension.find("frames"));
            if frames.is_none() {
                return error(
                    400,
                    "Bad Request",
                    "'gufo.frames' must be a positive legal frame count",
                    "invalid_frames",
                );
            }
        }
        if extension.contains("selected_frame") {
            selected_frame = json_frame(extension.find("selected_frame"));
            if selected_frame.is_none() {
                return error(
                    400,
                    "Bad Request",
                    "'gufo.selected_frame' must be a non-negative integer",
                    "invalid_selected_frame",
                );
            }
        }
    }
    if preset_explicit && !model_preset.is_empty() && preset != model_preset {
        return error(
            400,
            "Bad Request",
            "model alias and 'gufo.preset' must select the same preset",
            "preset_model_mismatch",
        );
    }
    let mut parameters = match resolve_generation_preset(service, &preset) {
        Ok(parameters) => parameters,
        Err(message) => return error(400, "Bad Request", &message, "invalid_preset"),
    };
    parameters.frames = frames.unwrap_or(duration_frames);
    match output_format.as_str() {
        "ppm" => {
            if parameters.preset != "development-256" || size != "256x256" {
                return error(
                    400,
                    "Bad Request",
                    "PPM output requires preset 'dev' and size '256x256'",
                    "invalid_output_format",
                );
            }
            parameters.selected_frames = vec![selected_frame.unwrap_or(parameters.frames / 2)];
        }
        "mp4" => {
            if !parameters.mux || selected_frame.is_some() {
                return error(
                    400,
                    "Bad Request",
                    "MP4 output requires a supported preset, duration, and resolution combination",
                    "invalid_output_format",
                );
            }
        }
        _ => {
            return error(
                400,
                "Bad Request",
                "'gufo.output_format' must be 'mp4' or 'ppm'",
                "invalid_output_format",
            );
        }
    }
    if let Err(message) = validate_generation_parameters(service, &parameters) {
        return error(400, "Bad Request", &message, "invalid_frames");
    }
    if parameters.frames != duration_frames {
        return error(
            400,
            "Bad Request",
            "'gufo.frames' must match the aligned 'seconds' duration",
            "invalid_frames",
        );
    }
    // Keyframe anchors (issue #177): multipart file parts or base64 data
    // URLs, decodable as PNG, JPEG or WebP before admission.
    let mut first_frame = Vec::new();
    let mut last_frame = Vec::new();
    let first_error = load_keyframe(&body, binary_fields, "first_frame", &mut first_frame);
    let last_error = load_keyframe(&body, binary_fields, "last_frame", &mut last_frame);
    if let Some(message) = first_error.or(last_error) {
        return error(400, "Bad Request", &message, "invalid_frame_image");
    }
    let created = service.create(VideoJobRequest {
        model,
        prompt,
        size,
        seconds,
        output_format,
        parameters,
        seed,
        first_frame_bytes: first_frame,
        last_frame_bytes: last_frame,
    });
    // The recording service admits nothing: always the queue-full answer.
    error(429, "Too Many Requests", &created, "video_queue_full").with_header("Retry-After", "1")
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

pub fn handle_video_api_request(
    request: &HttpRequest,
    service: &VideoJobService<'_>,
) -> Result<HttpResponse> {
    let method_not_allowed =
        || error(405, "Method Not Allowed", "method is not allowed", "method_not_allowed");
    let not_found = || error(404, "Not Found", "video job not found", "video_not_found");
    if request.path == VIDEOS_PATH {
        return if request.method == "POST" {
            create_video(request, service)
        } else {
            Ok(method_not_allowed())
        };
    }
    let Some((_, content)) = parse_video_path(&request.path) else {
        return Ok(not_found());
    };
    // The recording service finds no job for a lookup, content or deletion.
    Ok(match (content, request.method.as_str()) {
        (true, "GET") | (false, "GET" | "DELETE") => not_found(),
        _ => method_not_allowed(),
    })
}
