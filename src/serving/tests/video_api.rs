//! Port of Gufo v0.40.0's `tests/serving/api/video_api_test.cpp`, with the
//! fake runner as the generation of a fake MiniMax H3 model
//! (`fake_video`), whose presets and checks Gufo's test takes from the
//! registered provider.

mod fake_video;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use gufo_core::json::Value;
use gufo_core::text::Error;
use gufo_ext_video::{
    CancellationCheck, VideoError, VideoModel, VideoProgress, VideoRequest, VideoTelemetry,
};
use gufo_serve::http::{HttpRequest, HttpResponse};
use gufo_serve::video_api::handle_video_api_request;
use gufo_serve::video_jobs::{VideoJobService, VideoJobServiceOptions};
use sha2::{Digest, Sha256};

use fake_video::FakeVideoModel;

fn next_id() -> String {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    format!("video_{:024x}", COUNTER.fetch_add(1, Ordering::Relaxed) + 1)
}

#[derive(Default)]
struct RunnerState {
    released: bool,
    calls: usize,
    latest: VideoRequest,
}

struct FakeRunner {
    blocked: bool,
    state: Mutex<RunnerState>,
    condition: Condvar,
}

fn failed(message: impl Into<String>) -> VideoError {
    VideoError::Failed(Error::runtime(message))
}

impl FakeRunner {
    fn new(blocked: bool) -> Arc<Self> {
        Arc::new(Self { blocked, state: Mutex::default(), condition: Condvar::new() })
    }

    fn run(
        &self,
        request: &VideoRequest,
        cancellation: CancellationCheck<'_>,
        progress: VideoProgress<'_>,
    ) -> Result<VideoTelemetry, VideoError> {
        {
            let mut state = self.state.lock().expect("runner");
            state.calls += 1;
            state.latest = request.clone();
        }
        self.condition.notify_all();
        progress("denoiser", 1, 2);
        {
            let mut state = self.state.lock().expect("runner");
            while self.blocked && !state.released && !cancellation() {
                state =
                    self.condition.wait_timeout(state, Duration::from_millis(5)).expect("runner").0;
            }
        }
        if cancellation() {
            return Err(failed("cancelled"));
        }
        let io = |error: std::io::Error| failed(error.to_string());
        if request.parameters.mux {
            let output = request.output_path.as_ref().expect("output path");
            fs::create_dir_all(output.parent().expect("parent")).map_err(io)?;
            fs::write(output, "fake-video-content").map_err(io)?;
        } else {
            let frames = request.frames_directory.as_ref().expect("frames directory");
            fs::create_dir_all(frames).map_err(io)?;
            let frame = request.parameters.selected_frames[0];
            fs::write(frames.join(format!("frame-{frame:04}.ppm")), "P6\n1 1\n255\nabc")
                .map_err(io)?;
        }
        Ok(VideoTelemetry::default())
    }

    fn wait_for_calls(&self, expected: usize) {
        let state = self.state.lock().expect("runner");
        let (_state, timeout) = self
            .condition
            .wait_timeout_while(state, Duration::from_secs(5), |s| s.calls < expected)
            .expect("runner");
        assert!(!timeout.timed_out(), "timed out waiting for fake runner");
    }

    fn release(&self) {
        self.state.lock().expect("runner").released = true;
        self.condition.notify_all();
    }

    fn latest(&self) -> VideoRequest {
        self.state.lock().expect("runner").latest.clone()
    }
}

/// `Options`: the fake runner as the model's generation; `model` is false
/// for a service without a model (Gufo's test before the provider is
/// registered).
fn options(root: &Path, runner: &Arc<FakeRunner>, model: bool) -> VideoJobServiceOptions {
    let runner = runner.clone();
    let model: Option<Arc<dyn VideoModel>> = model.then(|| {
        FakeVideoModel::new(Box::new(move |request, cancellation, progress| {
            runner.run(request, cancellation, progress)
        })) as Arc<dyn VideoModel>
    });
    VideoJobServiceOptions {
        model_root: "/private/models/MiniMax-H3".into(),
        source_manifest: Some("/private/manifest.json".into()),
        storage_root: root.to_path_buf(),
        queue_capacity: 1,
        artifact_ttl: Duration::from_secs(60),
        model_aliases: Vec::new(),
        validate_model_inventory: false,
        id_factory: Some(Box::new(next_id)),
        now: Some(Box::new(|| 1000)),
        model,
        resolve: None,
    }
}

fn ready(options: VideoJobServiceOptions) -> Arc<VideoJobService> {
    let service = VideoJobService::new(options);
    assert!(service.ready(), "{}", service.initialization_error());
    Arc::new(service)
}

fn service(root: &Path, runner: &Arc<FakeRunner>) -> Arc<VideoJobService> {
    ready(options(root, runner, true))
}

fn send(
    service: &Arc<VideoJobService>,
    method: &str,
    path: &str,
    body: &[u8],
    range: &str,
    content_type: &str,
) -> HttpResponse {
    let mut request = HttpRequest {
        method: method.into(),
        path: path.into(),
        body: body.to_vec(),
        ..HttpRequest::default()
    };
    if !range.is_empty() {
        request.headers.push(("RaNgE".into(), range.into()));
    }
    if !content_type.is_empty() {
        request.headers.push(("CoNtEnT-TyPe".into(), content_type.into()));
    }
    handle_video_api_request(&request, service).expect("video API")
}

fn post(service: &Arc<VideoJobService>, body: &str) -> HttpResponse {
    send(service, "POST", "/v1/videos", body.as_bytes(), "", "")
}

fn post_json(service: &Arc<VideoJobService>, body: &str) -> HttpResponse {
    send(service, "POST", "/v1/videos", body.as_bytes(), "", "application/json")
}

fn get(service: &Arc<VideoJobService>, path: &str) -> HttpResponse {
    send(service, "GET", path, b"", "", "")
}

fn text(response: &HttpResponse) -> String {
    String::from_utf8_lossy(&response.body).into_owned()
}

fn multipart(boundary: &str, fields: &[(&str, &str)]) -> Vec<u8> {
    let mut body = String::new();
    for (name, value) in fields {
        body.push_str(&format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
        ));
    }
    body.push_str(&format!("--{boundary}--\r\n"));
    body.into_bytes()
}

/// `MultipartWithFile`: the text fields, then one file part.
fn multipart_with_file(
    boundary: &str,
    fields: &[(&str, &str)],
    file_field: &str,
    filename: &str,
    bytes: &[u8],
) -> Vec<u8> {
    let mut body = multipart(boundary, fields);
    body.truncate(body.len() - boundary.len() - 6);
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; \
             filename=\"{filename}\"\r\nContent-Type: image/png\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

fn created_id(response: &HttpResponse) -> String {
    gufo_core::json::parse(&response.body).expect("JSON").member_str("id", "")
}

fn wait_completed(service: &Arc<VideoJobService>, id: &str) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if text(&get(service, &format!("/v1/videos/{id}"))).contains("\"status\":\"completed\"") {
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    panic!("video API job did not complete");
}

/// An 8x8 RGB PNG (deterministic), shared by the keyframe anchor tests.
const TEST_PNG_HEX: &str = concat!(
    "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc000000d3",
    "49",
    "44415478da01c80037ff00890e1b896bb8a51d9175f4f62070f7458b646d01cd846a820061",
    "25",
    "9381f9d054edc912acceee87efd4e2fcb59d8530c7da0045b40b0b32e8b78d01e387a69985",
    "e7",
    "d495948ef83db07832006e99832f770077db39e9e57ef74adf95032c71f1f5badb8a002fb5",
    "fb",
    "e52618bcb871f32656b9b6d7128bc4136aad9351e20078e9738ea030a904a918aa2eeea9cf",
    "75",
    "8f5ce44265893b3a005613eb7a4548db9fe13fd1068003c7926df491591d77f792006f1563",
    "62",
    "7560ef6a1999fadeb3a4bf69878c838ed546e6ea8a8b677f8f947a010000000049454e44ae",
    "42",
    "6082",
);

fn hex_to_bytes(hex: &str) -> Vec<u8> {
    let (pairs, _) = hex.as_bytes().as_chunks::<2>();
    pairs
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).expect("hex"), 16).expect("hex"))
        .collect()
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// `StagedSha256`.
fn staged_sha256(path: &Path) -> String {
    sha256_hex(&fs::read(path).expect("staged anchor"))
}

fn path(path: &Option<PathBuf>) -> &Path {
    path.as_deref().expect("staged anchor path")
}

#[test]
fn lifecycle_and_range() {
    let base = tempfile::tempdir().expect("tempdir");
    let runner = FakeRunner::new(false);
    let service = service(&base.path().join("lifecycle"), &runner);
    let request = r#"{"model":"minimax-h3-dev","prompt":"private fox prompt","size":"256x256","seconds":"1","gufo":{"seed":7,"frames":22,"output_format":"ppm","selected_frame":4}}"#;
    let created = send(
        &service,
        "POST",
        "/v1/videos",
        request.as_bytes(),
        "",
        "application/json; charset=utf-8",
    );
    assert!(
        created.status == 202
            && !text(&created).contains("private fox prompt")
            && text(&created).contains("\"status\":\"queued\""),
        "create returns a private, queued video object"
    );
    let id = created_id(&created);
    assert!(!id.is_empty(), "create response includes an ID");
    assert!(
        created.log_details.contains(&format!("job={id}"))
            && !created.log_details.contains("private fox prompt"),
        "request diagnostics link the worker job without logging the prompt"
    );
    runner.wait_for_calls(1);
    wait_completed(&service, &id);
    let generation = runner.latest();
    assert!(
        generation.seed == 7
            && generation.parameters.preset == "development-256"
            && generation.parameters.frames == 22
            && generation.parameters.selected_frames == vec![4]
            && !generation.parameters.mux,
        "HTTP adapter preserves direct generation parameters"
    );
    let content = get(&service, &format!("/v1/videos/{id}/content"));
    assert!(
        content.status == 200 && content.body == b"P6\n1 1\n255\nabc",
        "completed diagnostic frame is returned"
    );
    let partial = send(&service, "GET", &format!("/v1/videos/{id}/content"), b"", "bytes=0-4", "");
    assert!(
        partial.status == 206 && partial.body == b"P6\n1 ",
        "single HTTP byte range is returned"
    );
    assert!(
        partial
            .headers
            .iter()
            .any(|(name, value)| name == "Content-Range" && value == "bytes 0-4/14"),
        "partial content includes a stable Content-Range"
    );
    let invalid_range =
        send(&service, "GET", &format!("/v1/videos/{id}/content"), b"", "bytes=99-100", "");
    assert_eq!(invalid_range.status, 416, "unsatisfiable range returns HTTP 416");
    let deleted = send(&service, "DELETE", &format!("/v1/videos/{id}"), b"", "", "");
    assert!(
        deleted.status == 200 && text(&deleted).contains("\"deleted\":true"),
        "DELETE returns a deletion object"
    );
    assert_eq!(
        get(&service, &format!("/v1/videos/{id}")).status,
        404,
        "deleted jobs are no longer visible"
    );
}

#[test]
fn validation() {
    let base = tempfile::tempdir().expect("tempdir");
    let runner = FakeRunner::new(false);
    let mut options = options(&base.path().join("validation"), &runner, true);
    // One configured alias exercises the repeated --served-model-name path
    // (Gufo #957); every other name check below stays unserved.
    options.model_aliases = vec!["swap-alias".into()];
    let service = ready(options);
    let fullres = post(
        &service,
        r#"{"model":"minimax-h3","prompt":"A goalkeeper saves a shot","size":"1344x768","seconds":5}"#,
    );
    assert_eq!(fullres.status, 202, "released full-resolution API request accepted");
    runner.wait_for_calls(1);
    let p = runner.latest().parameters;
    assert!(
        p.preset == "exact-1344x768"
            && p.internal_width == 1344
            && p.internal_height == 768
            && p.frames == 124
            && p.evaluations == 49,
        "API maps 1344x768 five-second request to the exact preset"
    );
    wait_completed(&service, &created_id(&fullres));

    // A configured alias creates a job on the root model and reports the
    // canonical ID; an unserved name stays rejected (Gufo #957).
    let aliased =
        post(&service, r#"{"model":"swap-alias","prompt":"x","size":"1344x768","seconds":5}"#);
    assert!(
        aliased.status == 202 && text(&aliased).contains("\"model\":\"minimax-h3\""),
        "configured aliases create root-model jobs: {}",
        text(&aliased)
    );
    runner.wait_for_calls(2);
    assert_eq!(
        runner.latest().parameters.preset,
        "exact-1344x768",
        "the alias request resolves like the root model"
    );
    wait_completed(&service, &created_id(&aliased));
    assert_eq!(
        post(&service, r#"{"model":"swap-typo","prompt":"x","seconds":"1"}"#).status,
        400,
        "names the video process does not serve stay rejected"
    );

    let expect_error = |body: &str, code: &str, message: &str| {
        let response = post(&service, body);
        assert!(
            response.status == 400 && text(&response).contains(code),
            "{message}: {}",
            text(&response)
        );
        response
    };
    expect_error(
        r#"{"model":"minimax-h3","prompt":"x","seconds":"1","input_reference":"secret.png"}"#,
        "unsupported_input_reference",
        "future conditioning inputs fail closed",
    );
    assert_eq!(
        post(
            &service,
            r#"{"model":"minimax-h3","prompt":"x","size":"512x512","seconds":"1","gufo":{"preset":"dev","output_format":"mp4"}}"#
        )
        .status,
        400,
        "development preset cannot silently produce MP4"
    );
    expect_error(
        r#"{"model":"minimax-h3-fast","prompt":"x","size":"512x512","seconds":"1","gufo":{"preset":"exact"}}"#,
        "preset_model_mismatch",
        "model aliases cannot drift from the frozen preset",
    );
    let too_short = expect_error(
        r#"{"model":"minimax-h3-dev","prompt":"x","size":"256x256","seconds":"1","gufo":{"frames":5,"output_format":"ppm","selected_frame":4}}"#,
        "invalid_frames",
        "sub-chunk requests fail before the released VisualVAE is invoked",
    );
    assert!(text(&too_short).contains("at least 22 aligned frames"));
    expect_error(
        r#"{"model":"minimax-h3","prompt":"x","size":512,"seconds":"1","silent_typo":true}"#,
        "invalid_parameter_type",
        "unknown top-level fields are ignored, as in other OpenAI servers",
    );
    expect_error(
        r#"{"model":"minimax-h3","model":"minimax-h3-fast","prompt":"x","seconds":"1"}"#,
        "parse_error",
        "duplicate JSON fields fail closed",
    );
    expect_error(
        r#"{"model":"minimax-h3","prompt":"x","seconds":"1"} trailing"#,
        "parse_error",
        "trailing JSON input fails closed",
    );
    expect_error(
        r#"{"model":"minimax-h3","prompt":"x","seconds":"1","gufo":{"seed":1e}}"#,
        "parse_error",
        "malformed JSON numbers fail closed",
    );
    expect_error(
        r#"{"model":"minimax-h3","prompt":"x","size":512,"seconds":"1"}"#,
        "invalid_parameter_type",
        "wrongly typed optional fields do not fall back to defaults",
    );
    assert_eq!(
        get(&service, "/v1/videos/../../private").status,
        404,
        "path traversal-like IDs fail closed"
    );

    let boundary = "gufo-openai-video-boundary";
    let accepted = send(
        &service,
        "POST",
        "/v1/videos",
        &multipart(
            boundary,
            &[
                ("model", "minimax-h3-fast"),
                ("prompt", "A red fox walking through snow"),
                ("size", "512x512"),
                ("seconds", "1"),
            ],
        ),
        "",
        "multipart/form-data; boundary=\"gufo-openai-video-boundary\"",
    );
    assert_eq!(accepted.status, 202, "OpenAI-style multipart text-to-video request is admitted");
    runner.wait_for_calls(3);
    assert_eq!(
        runner.latest().parameters.preset,
        "fast-384",
        "multipart request preserves the selected H3 mode"
    );
    let duplicate = send(
        &service,
        "POST",
        "/v1/videos",
        &multipart(
            boundary,
            &[("model", "minimax-h3"), ("prompt", "first"), ("prompt", "second"), ("seconds", "1")],
        ),
        "",
        "multipart/form-data; boundary=gufo-openai-video-boundary",
    );
    assert!(
        duplicate.status == 400 && text(&duplicate).contains("invalid_multipart_form"),
        "multipart duplicate fields fail closed"
    );
    let reference_body = "--gufo-openai-video-boundary\r\n\
         Content-Disposition: form-data; name=\"model\"\r\n\r\n\
         minimax-h3\r\n\
         --gufo-openai-video-boundary\r\n\
         Content-Disposition: form-data; name=\"prompt\"\r\n\r\n\
         x\r\n\
         --gufo-openai-video-boundary\r\n\
         Content-Disposition: form-data; name=\"seconds\"\r\n\r\n\
         1\r\n\
         --gufo-openai-video-boundary\r\n\
         Content-Disposition: form-data; name=\"input_reference\"; filename=\"frame.png\"\r\n\
         Content-Type: image/png\r\n\r\n\
         not-an-image\r\n\
         --gufo-openai-video-boundary--\r\n";
    let multipart_reference = send(
        &service,
        "POST",
        "/v1/videos",
        reference_body.as_bytes(),
        "",
        "multipart/form-data; boundary=gufo-openai-video-boundary",
    );
    assert!(
        multipart_reference.status == 400
            && text(&multipart_reference).contains("unsupported_input_reference"),
        "multipart first-frame conditioning remains explicit future work"
    );
    let unsupported_media = send(
        &service,
        "POST",
        "/v1/videos",
        b"model=minimax-h3",
        "",
        "application/x-www-form-urlencoded",
    );
    assert!(
        unsupported_media.status == 415
            && text(&unsupported_media).contains("unsupported_media_type"),
        "unsupported create content types fail explicitly"
    );
}

/// Forms are read per RFC 7578 (Gufo #1176): the parser's messages for
/// malformed bodies, the API's own for the boundary, repeated names and more
/// than 16 fields; a Content-Type that is no form takes the JSON path.
#[test]
fn multipart_rfc_7578() {
    let base = tempfile::tempdir().expect("tempdir");
    let runner = FakeRunner::new(false);
    let service = service(&base.path().join("multipart"), &runner);
    let fields = [
        ("model", "minimax-h3-fast"),
        ("prompt", "A red fox walking through snow"),
        ("seconds", "1"),
    ];
    let create = |body: &[u8], content_type: &str| {
        send(&service, "POST", "/v1/videos", body, "", content_type)
    };
    // An epilogue after the close delimiter's line is ignored, and the media
    // type ignores case.
    let mut body = multipart("b", &fields);
    body.extend_from_slice(b"epilogue");
    let accepted = create(&body, "Multipart/Form-Data; boundary=b");
    assert_eq!(accepted.status, 202, "{}", text(&accepted));
    let rejected = |body: &[u8], content_type: &str, message: &str| {
        let response = create(body, content_type);
        let response_text = text(&response);
        assert_eq!(response.status, 400, "{response_text}");
        assert!(
            response_text.contains("invalid_multipart_form")
                && response_text.contains(&format!("\"message\":\"{message}\"")),
            "{response_text}"
        );
    };
    let long = "x".repeat(71);
    rejected(
        &multipart(&long, &fields),
        &format!("multipart/form-data; boundary={long}"),
        "multipart video request has an invalid boundary",
    );
    rejected(
        &multipart("b", &[fields[0], fields[1], fields[1]]),
        "multipart/form-data; boundary=b",
        "multipart video request repeats a field",
    );
    let names: Vec<String> = (0..17).map(|index| format!("x{index}")).collect();
    let many: Vec<(&str, &str)> = names.iter().map(|name| (name.as_str(), "v")).collect();
    rejected(
        &multipart("b", &many),
        "multipart/form-data; boundary=b",
        "multipart video request contains too many fields",
    );
    let mut preamble = b"preamble\r\n".to_vec();
    preamble.extend(multipart("b", &fields));
    rejected(
        &preamble,
        "multipart/form-data; boundary=b",
        "multipart body has no opening boundary",
    );
    rejected(
        b"--b\r\nContent-Disposition: form-data; name=\"gufo\"\r\n\r\n[]\r\n--b--",
        "multipart/form-data; boundary=b",
        "multipart 'gufo' field must contain a JSON object",
    );
    let other = create(&multipart("b", &fields), "multipart/mixed; boundary=b");
    assert!(
        other.status == 415 && text(&other).contains("unsupported_media_type"),
        "{}",
        text(&other)
    );
}

#[test]
fn durations() {
    let base = tempfile::tempdir().expect("tempdir");
    let runner = FakeRunner::new(false);
    let service = service(&base.path().join("durations"), &runner);
    let mut calls = 0;
    for size in ["512x512", "1344x768"] {
        for (seconds, frames) in [("5", 124), ("8", 192), ("10", 243), ("14.375", 345)] {
            let response = post(
                &service,
                &format!(
                    r#"{{"model":"minimax-h3","prompt":"x","size":"{size}","seconds":{seconds}}}"#
                ),
            );
            assert_eq!(
                response.status,
                202,
                "numeric aligned duration accepted: {}",
                text(&response)
            );
            calls += 1;
            runner.wait_for_calls(calls);
            wait_completed(&service, &created_id(&response));
            assert_eq!(
                runner.latest().parameters.frames,
                frames,
                "duration reaches generation with official aligned frames"
            );
        }
    }
    let boundary = "h3-duration";
    let response = send(
        &service,
        "POST",
        "/v1/videos",
        &multipart(
            boundary,
            &[
                ("model", "minimax-h3"),
                ("prompt", "x"),
                ("size", "1344x768"),
                ("seconds", "14.375"),
            ],
        ),
        "",
        &format!("multipart/form-data; boundary={boundary}"),
    );
    assert_eq!(response.status, 202, "multipart accepts fractional duration");
    calls += 1;
    runner.wait_for_calls(calls);
    wait_completed(&service, &created_id(&response));
    assert_eq!(
        runner.latest().parameters.frames,
        345,
        "multipart resolves the maximum aligned duration"
    );
    for seconds in ["0", "4", "14.376", "15", "16"] {
        let response = post(
            &service,
            &format!(r#"{{"model":"minimax-h3","prompt":"x","seconds":"{seconds}"}}"#),
        );
        assert!(
            response.status == 400 && text(&response).contains("invalid_seconds"),
            "unsupported duration fails before job admission"
        );
    }
    let mismatch =
        post(&service, r#"{"model":"minimax-h3","prompt":"x","seconds":10,"gufo":{"frames":124}}"#);
    assert!(
        mismatch.status == 400 && text(&mismatch).contains("invalid_frames"),
        "explicit frames cannot disagree with duration"
    );
}

#[test]
fn long_prompts() {
    let base = tempfile::tempdir().expect("tempdir");
    let runner = FakeRunner::new(false);
    let service = service(&base.path().join("long-prompts"), &runner);
    let unicode = "e\u{301}".repeat(2048);
    let mut calls = 0;
    for prompt in ["A".repeat(8192), unicode] {
        for use_multipart in [false, true] {
            let (body, content_type) = if use_multipart {
                (
                    multipart(
                        "long-prompt",
                        &[("model", "minimax-h3"), ("prompt", &prompt), ("seconds", "1")],
                    ),
                    "multipart/form-data; boundary=long-prompt",
                )
            } else {
                let json = Value::object()
                    .with("model", "minimax-h3")
                    .with("prompt", prompt.as_str())
                    .with("seconds", "1");
                (json.dump().expect("JSON").into_bytes(), "application/json")
            };
            let response = send(&service, "POST", "/v1/videos", &body, "", content_type);
            assert_eq!(
                response.status, 202,
                "byte length does not replace the encoder's token limit"
            );
            calls += 1;
            runner.wait_for_calls(calls);
            assert_eq!(
                runner.latest().prompt,
                prompt,
                "HTTP and job admission preserve the entire UTF-8 prompt"
            );
            wait_completed(&service, &created_id(&response));
        }
    }
}

#[test]
fn queue_saturation() {
    let base = tempfile::tempdir().expect("tempdir");
    let runner = FakeRunner::new(true);
    let service = service(&base.path().join("queue"), &runner);
    let body = r#"{"model":"minimax-h3","prompt":"x","size":"512x512","seconds":"1","gufo":{"preset":"fast"}}"#;
    let first = post(&service, body);
    runner.wait_for_calls(1);
    let second = post(&service, body);
    let third = post(&service, body);
    assert!(
        first.status == 202 && second.status == 202 && third.status == 429,
        "one active and one queued request enforce bounded admission"
    );
    assert!(
        third.headers.iter().any(|(name, _)| name == "Retry-After"),
        "queue saturation supplies Retry-After"
    );
    assert_eq!(
        send(&service, "DELETE", &format!("/v1/videos/{}", created_id(&first)), b"", "", "").status,
        200,
        "active request can be cancelled through DELETE"
    );
    runner.wait_for_calls(2);
    runner.release();
}

#[test]
fn keyframe_anchors() {
    let base = tempfile::tempdir().expect("tempdir");
    let runner = FakeRunner::new(false);
    let service = service(&base.path().join("keyframes"), &runner);
    let png = hex_to_bytes(TEST_PNG_HEX);
    let png_sha = sha256_hex(&png);

    let created_body = format!(
        r#"{{"model":"minimax-h3-dev","prompt":"anchor adherence","size":"256x256","seconds":"1","gufo":{{"output_format":"ppm"}},"first_frame":"data:image/png;base64,{}"}}"#,
        gufo_base64::encode_to_string(&png)
    );
    let created = post_json(&service, &created_body);
    assert_eq!(created.status, 202, "keyframe data URL request is accepted: {}", text(&created));
    let id = created_id(&created);
    runner.wait_for_calls(1);
    let generation = runner.latest();
    assert!(
        generation.first_frame_path.is_some() && generation.last_frame_path.is_none(),
        "first-frame anchor reaches the runner alone"
    );
    let first = path(&generation.first_frame_path);
    assert!(first.exists(), "the staged anchor file exists inside the job directory");
    assert_eq!(staged_sha256(first), png_sha, "staged anchor bytes are verbatim");
    // Read job.json only once the worker is done replacing it.
    wait_completed(&service, &id);
    let persisted =
        fs::read_to_string(first.parent().expect("job directory").join("job.json")).expect("job");
    assert!(
        persisted.contains("keyframes") && persisted.contains(&png_sha),
        "job.json records keyframe provenance: {persisted}"
    );
    let deleted = send(&service, "DELETE", &format!("/v1/videos/{id}"), b"", "", "");
    assert!(
        deleted.status == 200 && !first.exists(),
        "DELETE sweeps staged anchors with the job directory"
    );

    let boundary = "gufo-keyframe-boundary";
    let body = multipart_with_file(
        boundary,
        &[
            ("model", "minimax-h3-dev"),
            ("prompt", "multipart anchor"),
            ("size", "256x256"),
            ("seconds", "1"),
            ("gufo", r#"{"output_format":"ppm"}"#),
        ],
        "last_frame",
        "scene.png",
        &png,
    );
    let uploaded = send(
        &service,
        "POST",
        "/v1/videos",
        &body,
        "",
        "multipart/form-data; boundary=gufo-keyframe-boundary",
    );
    assert_eq!(uploaded.status, 202, "multipart keyframe file part is accepted");
    runner.wait_for_calls(2);
    let from_upload = runner.latest();
    assert!(
        from_upload.first_frame_path.is_none() && from_upload.last_frame_path.is_some(),
        "multipart last_frame anchor reaches the runner"
    );
    assert_eq!(
        staged_sha256(path(&from_upload.last_frame_path)),
        png_sha,
        "multipart staged anchor bytes are verbatim"
    );
    wait_completed(&service, &created_id(&uploaded));

    let rejected = |body: &str, code: &str, message: &str| {
        let response = post_json(&service, body);
        assert!(
            response.status == 400 && text(&response).contains(code),
            "{message}: {}",
            text(&response)
        );
    };
    rejected(
        r#"{"model":"minimax-h3","prompt":"x","seconds":5,"first_frame":"data:image/png;base64,!!!!not base64!!!!"}"#,
        "invalid_frame_image",
        "an undecodable data URL anchor is rejected",
    );
    rejected(
        r#"{"model":"minimax-h3","prompt":"x","seconds":5,"first_frame":"https://example.com/frame.png"}"#,
        "invalid_frame_image",
        "a remote URL anchor is rejected without fetching",
    );
    rejected(
        r#"{"model":"minimax-h3","prompt":"x","seconds":5,"first_frame":7}"#,
        "invalid_frame_image",
        "a non-string anchor is rejected",
    );
    rejected(
        r#"{"model":"minimax-h3","prompt":"x","seconds":5,"references":["a"]}"#,
        "unsupported_input_reference",
        "ordered references remain rejected while keyframes work",
    );
}

/// Before registration: the decoder's first provider call reports the
/// missing provider as a duration error (here: a service without a model).
#[test]
fn provider_absent() {
    let base = tempfile::tempdir().expect("tempdir");
    let runner = FakeRunner::new(false);
    let service = ready(options(&base.path().join("absent"), &runner, false));
    let response = post(&service, r#"{"model":"minimax-h3","prompt":"x","seconds":"5"}"#);
    assert!(
        response.status == 400
            && text(&response).contains("\"code\":\"invalid_seconds\"")
            && text(&response).contains("video provider 'minimax-h3' not available"),
        "an absent provider rejects the duration: {}",
        text(&response)
    );
}
