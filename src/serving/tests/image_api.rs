//! Port of the image-API cases of `tests/models/qwen_image_21/model_test.cpp`
//! with a fake runner and codec; the tokenizer, PNG round trip, Lanczos
//! resize and flow schedule cases test the model and stay with it.

mod image_fixture;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use gufo_core::text::{Error, Result};
use gufo_ext_image::{
    Image, ImageCapabilities, ImageError, ImageLora, ImageLoraInfo, ImageRequest, ImageResult,
};
use gufo_serve::http::HttpRequest;
use gufo_serve::image_api::{
    ImageLoraOptions, ImageService, ImageServiceOptions, handle_image_api_request,
};
use gufo_serve::logging;
use gufo_serve::sdapi::handle_image_loras_request;
use image_fixture::{
    Adapters, FakeCodec, edit_body, edit_request, encoded, form, image, json_request, model,
    openai_message,
};

#[test]
fn image_service_contracts() {
    let calls = Arc::new(AtomicU64::new(0));
    let counter = calls.clone();
    let service = Arc::new(
        model(move |request, _| {
            let call = counter.fetch_add(1, Ordering::SeqCst) + 1;
            assert_eq!(request.prompt, "a red cube");
            assert!(request.width == 256 && request.height == 256);
            assert_eq!(request.seed, call + 40);
            Ok(ImageResult { image: image(), ..ImageResult::default() })
        })
        .service("image-test"),
    );
    let mut http = HttpRequest {
        method: "POST".into(),
        path: "/v1/images/generations".into(),
        headers: vec![("Content-Type".into(), "application/json".into())],
        // Unknown members such as DALL-E 3's `style` are ignored.
        body: br#"{"model":"image-test","prompt":"a red cube","size":"256x256","n":2,"seed":41,"style":"vivid"}"#
            .to_vec(),
        ..HttpRequest::default()
    };
    let response = handle_image_api_request(&http, &service).expect("handler");
    assert!(response.status == 200 && calls.load(Ordering::SeqCst) == 2);
    let json = gufo_core::json::parse(&response.body).expect("JSON");
    assert_eq!(json.find("data").expect("data").len(), 2);
    for body in [
        r#"{"prompt":"#,
        r#"{"prompt":"a red cube","seed":-1}"#,
        r#"{"prompt":"a red cube","n":1.5}"#,
        r#"{"prompt":"a red cube","n":0}"#,
        r#"{"prompt":"a red cube","output_format":"webp"}"#,
        r#"{"prompt":"a red cube","stream":true}"#,
        r#"{"prompt":"a red cube","size":"256x256junk"}"#,
    ] {
        http.body = body.as_bytes().to_vec();
        assert_eq!(
            handle_image_api_request(&http, &service).expect("handler").status,
            400,
            "{body}"
        );
    }
    http.body = br#"{"prompt":"a red cube","model":"unknown"}"#.to_vec();
    assert_eq!(handle_image_api_request(&http, &service).expect("handler").status, 404);

    http.path = "/v1/images/edits".into();
    http.headers =
        vec![("Content-Type".into(), "multipart/form-data; boundary=\"boundary\"".into())];
    let png = FakeCodec.encode_png(&image()).expect("encode");
    let mut body =
        b"--boundary\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"x.png\"\r\n\
                     Content-Type: image/png\r\n\r\n"
            .to_vec();
    body.extend_from_slice(&png);
    for (name, value) in
        [("model", "image-test"), ("prompt", "a red cube"), ("size", "256x256"), ("seed", "43")]
    {
        body.extend_from_slice(
            format!(
                "\r\n--boundary\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(b"\r\n--boundary--\r\n");
    http.body = body;
    assert!(
        handle_image_api_request(&http, &service).expect("handler").status == 200
            && calls.load(Ordering::SeqCst) == 3
    );
    http.body.truncate(http.body.len() - 8);
    assert_eq!(handle_image_api_request(&http, &service).expect("handler").status, 400);
}

#[test]
fn methods_and_failures() {
    let service =
        Arc::new(model(|_, _| Err(Error::runtime("device lost").into())).service("image-test"));
    let mut http = HttpRequest {
        method: "GET".into(),
        path: "/v1/images/generations".into(),
        ..HttpRequest::default()
    };
    let response = handle_image_api_request(&http, &service).expect("handler");
    assert!(
        response.status == 400
            && String::from_utf8_lossy(&response.body).contains("invalid_method")
    );
    http.method = "POST".into();
    http.headers = vec![("Content-Type".into(), "application/json".into())];
    http.body = br#"{"prompt":"x","size":"256x256"}"#.to_vec();
    let response = handle_image_api_request(&http, &service).expect("handler");
    let body = String::from_utf8_lossy(&response.body).into_owned();
    assert!(
        response.status == 500
            && body.contains("\"type\":\"server_error\"")
            && body.contains("image_generation_failed")
            && body.contains("\"param\":null"),
        "{body}"
    );
    assert!(
        model(|_, _| Err(Error::runtime("x").into()))
            .named("", &[])
            .serve(ImageServiceOptions::default())
            .is_err()
    );
}

/// Gufo 0.34.0's wording for a refused background (Gufo #1050).
#[test]
fn background_error_uses_gufo_wording() {
    let service = Arc::new(
        model(|_, _| Ok(ImageResult { image: image(), ..ImageResult::default() }))
            .service("image-test"),
    );
    let http = HttpRequest {
        method: "POST".into(),
        path: "/v1/images/generations".into(),
        headers: vec![("Content-Type".into(), "application/json".into())],
        body: br#"{"prompt":"x","size":"256x256","background":"sepia"}"#.to_vec(),
        ..HttpRequest::default()
    };
    let response = handle_image_api_request(&http, &service).expect("handler");
    assert_eq!(response.status, 400);
    let json = gufo_core::json::parse(&response.body).expect("JSON");
    assert_eq!(
        json.find("error").expect("error").member_str("message", ""),
        "background must be auto, opaque or transparent"
    );
}

/// Turbo (Gufo #784): omitted steps reach the runner as 0, which owns the
/// checkpoint default and refuses other counts, for generation and edits.
#[test]
fn turbo_steps_are_resolved_by_the_runner() {
    let seen: Arc<Mutex<Vec<ImageRequest>>> = Arc::default();
    let captured = Arc::clone(&seen);
    let service = Arc::new(
        model(move |request, _| {
            // Qwen-Image-2.1-Turbo's ResolveSteps.
            let steps = if request.steps == 0 { 8 } else { request.steps };
            if steps != 8 {
                return Err(Error::invalid(
                    "Qwen-Image-2.1-Turbo requires its fixed eight-step schedule",
                )
                .into());
            }
            captured.lock().unwrap().push(ImageRequest { steps, ..request.clone() });
            Ok(ImageResult { image: image(), ..ImageResult::default() })
        })
        .service("turbo-test"),
    );
    let mut http = HttpRequest {
        method: "POST".into(),
        path: "/v1/images/generations".into(),
        headers: vec![("Content-Type".into(), "application/json".into())],
        ..HttpRequest::default()
    };
    let status =
        |http: &HttpRequest| handle_image_api_request(http, &service).expect("handler").status;
    for body in
        [r#"{"prompt":"cube","size":"256x256"}"#, r#"{"prompt":"cube","steps":8,"size":"256x256"}"#]
    {
        http.body = body.as_bytes().to_vec();
        assert_eq!(status(&http), 200, "{body}");
    }
    assert_eq!(seen.lock().unwrap().len(), 2);
    for steps in [0, 2, 7, 9, 40, 100] {
        http.body = format!(r#"{{"prompt":"cube","steps":{steps}}}"#).into_bytes();
        assert_eq!(status(&http), 400, "{steps}");
    }
    http.path = "/v1/images/edits".into();
    assert_eq!(status(&http), 400);
    assert_eq!(seen.lock().unwrap().len(), 2);
    // Editing shares the ordered-reference path, background framing and
    // independent outputs; only the schedule differs.
    http.headers = vec![("Content-Type".into(), "multipart/form-data; boundary=boundary".into())];
    let mask = Image {
        width: 2,
        height: 2,
        rgba: vec![255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255],
    };
    for steps in [None, Some("8")] {
        let mut fields = vec![
            ("model", "turbo-test"),
            ("prompt", "edit image one using image two"),
            ("size", "256x256"),
            ("seed", "77"),
            ("background", "transparent"),
            ("n", "2"),
        ];
        fields.extend(steps.map(|steps| ("steps", steps)));
        http.body = edit_body(&[image(), mask.clone()], &fields);
        let edited = handle_image_api_request(&http, &service).expect("handler");
        assert_eq!(edited.status, 200);
        let json = gufo_core::json::parse(&edited.body).expect("JSON");
        assert_eq!(json.find("data").expect("data").len(), 2);
        let seen = seen.lock().unwrap();
        for (i, captured) in seen[seen.len() - 2..].iter().enumerate() {
            assert!(captured.steps == 8 && captured.images.len() == 2);
            assert_eq!(captured.images[0].rgba, image().rgba);
            assert_eq!(captured.images[1].rgba, mask.rgba);
            assert_eq!(captured.seed, 77 + i as u64);
            assert!(captured.prompt.contains("RGBA image with transparency"));
        }
    }
    let accepted = seen.lock().unwrap().len();
    for steps in ["0", "7", "9", "40"] {
        http.body = edit_body(&[image()], &[("prompt", "x"), ("steps", steps)]);
        assert_eq!(status(&http), 400, "{steps}");
    }
    http.body = edit_body(&[], &[("prompt", "x"), ("steps", "8")]);
    assert_eq!(status(&http), 400);
    assert_eq!(seen.lock().unwrap().len(), accepted);
    // The framing follows the request checks, as Gufo's provider applies it
    // (`ConditionPrompt`): the 64 KiB limit counts the prompt alone.
    http.path = "/v1/images/generations".into();
    http.headers = vec![("Content-Type".into(), "application/json".into())];
    let prompt = "p".repeat(64 << 10);
    for (extra, expected) in [("", 200), ("p", 400)] {
        http.body = format!(
            r#"{{"prompt":"{prompt}{extra}","size":"256x256","background":"transparent"}}"#
        )
        .into_bytes();
        assert_eq!(status(&http), expected, "{}", prompt.len() + extra.len());
    }
    let framed = seen.lock().unwrap().last().expect("generated").prompt.clone();
    assert!(framed.starts_with("This is an RGBA image") && framed.contains(&prompt));
}

/// Records every registration; reports a fixed active set.
struct FakeLoras {
    added: Mutex<Vec<(String, PathBuf)>>,
    active: Vec<ImageLora>,
}

impl Adapters for FakeLoras {
    fn add_lora(&self, name: &str, path: &Path) -> Result<ImageLoraInfo> {
        if name == "broken" {
            return Err(Error::runtime(format!("{}: invalid safetensors file", path.display())));
        }
        self.added
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((name.to_owned(), path.to_owned()));
        Ok(ImageLoraInfo { format: "peft+alpha".into(), targets: 7, min_rank: 4, max_rank: 16 })
    }

    fn active_loras(&self) -> Vec<ImageLora> {
        self.active.clone()
    }
}

fn lora(name: &str, scale: f32) -> ImageLora {
    ImageLora { name: name.into(), scale }
}

fn files(entries: &[(&str, &str)]) -> Vec<(String, PathBuf)> {
    entries.iter().map(|(name, path)| ((*name).to_owned(), PathBuf::from(path))).collect()
}

/// The adapter cases of Gufo #861's `model_test.cpp`: the `loras` field in
/// JSON and edit forms, defaults, limits, and `GET /sdapi/v1/loras`.
#[test]
fn lora_selection_and_listing() {
    let seen: Arc<Mutex<Vec<ImageLora>>> = Arc::default();
    let captured = Arc::clone(&seen);
    let service = Arc::new(
        model(move |request, _| {
            *captured.lock().unwrap() = request.loras.clone();
            Ok(ImageResult { image: image(), ..ImageResult::default() })
        })
        // Without an adapter registry every adapter is registered unread.
        .serve(ImageServiceOptions {
            model_id: "image-test".into(),
            loras: ImageLoraOptions {
                files: files(&[
                    ("style", "/nonexistent/style.safetensors"),
                    ("ink", "/x/ink.safetensors"),
                ]),
                defaults: vec![lora("style", 0.8)],
            },
            ..ImageServiceOptions::default()
        })
        .expect("loras"),
    );
    let mut http = HttpRequest {
        method: "POST".into(),
        path: "/v1/images/generations".into(),
        headers: vec![("Content-Type".into(), "application/json".into())],
        ..HttpRequest::default()
    };
    let mut generate = |loras: &str| {
        http.body = format!(
            r#"{{"prompt":"a red cube","size":"256x256"{}}}"#,
            if loras.is_empty() { String::new() } else { format!(r#","loras":{loras}"#) }
        )
        .into_bytes();
        handle_image_api_request(&http, &service).expect("handler").status
    };
    assert_eq!(generate(""), 200);
    assert_eq!(*seen.lock().unwrap(), [lora("style", 0.8)]);
    assert_eq!(generate("[]"), 200);
    assert!(seen.lock().unwrap().is_empty());
    assert_eq!(generate(r#"[{"name":"ink","scale":0.8},{"name":"style"}]"#), 200);
    assert_eq!(*seen.lock().unwrap(), [lora("ink", 0.8), lora("style", 1.0)]);
    seen.lock().unwrap().clear();
    for bad in [
        r#"[{"name":"unknown"}]"#,
        r#"[{"name":"ink"},{"name":"ink"}]"#,
        r#"[{"name":"ink","scale":"x"}]"#,
        r#"[{"name":"ink","path":"/x"}]"#,
        r#"{"name":"ink"}"#,
        r#""ink""#,
        r#"[{"scale":1}]"#,
        r#"["ink"]"#,
        r#"[{"name":"ink","scale":11}]"#,
        r#"[{"name":"ink","scale":1e40}]"#,
        r#"[{"name":"ink","scale":1e300}]"#,
    ] {
        assert_eq!(generate(bad), 400, "{bad}");
        assert!(seen.lock().unwrap().is_empty(), "{bad}");
    }
    let message = |http: &HttpRequest, service: &Arc<ImageService>| {
        let response = handle_image_api_request(http, service).expect("handler");
        let json = gufo_core::json::parse(&response.body).expect("JSON");
        json.find("error").expect("error").member_str("message", "")
    };
    http.body = br#"{"prompt":"a red cube","loras":[{"name":"unknown"}]}"#.to_vec();
    assert_eq!(message(&http, &service), "unknown LoRA adapter: unknown");

    // More than 16 distinct registered adapters.
    let names: Vec<String> = (0..17).map(|i| format!("a{i}")).collect();
    let capped = Arc::new(
        model(|_, _| Ok(ImageResult::default()))
            .serve(ImageServiceOptions {
                model_id: "image-test".into(),
                loras: ImageLoraOptions {
                    files: names
                        .iter()
                        .map(|name| (name.clone(), PathBuf::from(format!("/x/{name}.safetensors"))))
                        .collect(),
                    defaults: Vec::new(),
                },
                ..ImageServiceOptions::default()
            })
            .expect("loras"),
    );
    let many: Vec<String> = names.iter().map(|name| format!(r#"{{"name":"{name}"}}"#)).collect();
    http.body = format!(r#"{{"prompt":"a red cube","loras":[{}]}}"#, many.join(",")).into_bytes();
    assert!(message(&http, &capped).contains("at most 16"));

    // Multipart edits carry `loras` as a JSON field.
    http.path = "/v1/images/edits".into();
    http.headers =
        vec![("Content-Type".into(), "multipart/form-data; boundary=\"boundary\"".into())];
    http.body = edit_body(
        &[image()],
        &[
            ("prompt", "a red cube"),
            ("size", "256x256"),
            ("loras", r#"[{"name":"ink","scale":-0.25}]"#),
        ],
    );
    assert_eq!(handle_image_api_request(&http, &service).expect("handler").status, 200);
    assert_eq!(*seen.lock().unwrap(), [lora("ink", -0.25)]);

    http.method = "GET".into();
    http.path = "/sdapi/v1/loras".into();
    http.headers.clear();
    http.body.clear();
    let listed = handle_image_loras_request(&http, &service);
    assert_eq!(listed.status, 200);
    let list = gufo_core::json::parse(&listed.body).expect("JSON");
    assert!(list.is_array() && list.len() == 2);
    let (style, ink) = (&list.items()[0], &list.items()[1]);
    assert_eq!(style.member_str("name", ""), "style");
    assert_eq!(style.member_str("alias", ""), "style");
    assert_eq!(style.member_str("path", ""), "style.safetensors");
    assert_eq!(style.member_str("display_path", ""), "style.safetensors");
    assert_eq!(ink.member_str("path", ""), "ink.safetensors");
    assert!(style.find("metadata").expect("metadata").is_object());
    // Listed as the shortest float text.
    assert_eq!(style.find("default_scale").expect("scale").as_double(0.0), 0.8);
    assert!(ink.find("default_scale").expect("scale").is_null());
    // Without a model nothing is merged.
    assert!(style.find("active_scale").expect("scale").is_null());
    assert!(ink.find("active_scale").expect("scale").is_null());
    // Gufo #1214: stable-diffusion.cpp's error shape and 405.
    http.method = "POST".into();
    let refused = handle_image_loras_request(&http, &service);
    assert_eq!(refused.status, 405);
    let body = gufo_core::json::parse(&refused.body).expect("JSON");
    assert_eq!(body.len(), 1);
    assert_eq!(body.member_str("error", ""), "/sdapi/v1/loras requires GET");
}

/// A model registers every startup adapter (its errors stop the service),
/// reports its active set, and adapters sharing a file name keep unique
/// selection paths with their full paths shown, as in stable-diffusion.cpp.
#[test]
fn lora_registration_and_shared_file_names() {
    let adapters = Arc::new(FakeLoras { added: Mutex::default(), active: vec![lora("b", 0.3)] });
    let service = model(|_, _| Ok(ImageResult::default()))
        .with_adapters(adapters.clone())
        .serve(ImageServiceOptions {
            model_id: "image-test".into(),
            loras: ImageLoraOptions {
                files: files(&[
                    ("a", "/x/one/lora.safetensors"),
                    ("b", "/x/two/lora.safetensors"),
                    ("c", "/x/c.safetensors"),
                ]),
                defaults: Vec::new(),
            },
            ..ImageServiceOptions::default()
        })
        .expect("loras");
    assert_eq!(
        *adapters.added.lock().unwrap(),
        files(&[
            ("a", "/x/one/lora.safetensors"),
            ("b", "/x/two/lora.safetensors"),
            ("c", "/x/c.safetensors"),
        ])
    );
    let http = HttpRequest {
        method: "GET".into(),
        path: "/sdapi/v1/loras".into(),
        ..HttpRequest::default()
    };
    let shared =
        gufo_core::json::parse(&handle_image_loras_request(&http, &service).body).expect("JSON");
    assert_eq!(shared.len(), 3);
    let item = |i: usize, key: &str| shared.items()[i].member_str(key, "");
    assert_eq!(item(0, "path"), "a/lora.safetensors");
    assert_eq!(item(0, "display_path"), "/x/one/lora.safetensors");
    assert_eq!(item(1, "path"), "b/lora.safetensors");
    assert_eq!(item(1, "display_path"), "/x/two/lora.safetensors");
    assert_eq!(item(2, "path"), "c.safetensors");
    assert_eq!(item(2, "display_path"), "c.safetensors");
    let metadata = shared.items()[0].find("metadata").expect("metadata");
    assert_eq!(metadata.member_str("format", ""), "peft+alpha");
    assert_eq!(metadata.member_double("targets", 0.0), 7.0);
    assert_eq!(metadata.member_str("rank", ""), "4-16");
    let active = |i: usize| shared.items()[i].find("active_scale").expect("scale").clone();
    assert!(active(0).is_null());
    assert_eq!(active(1).as_double(0.0), 0.3);

    let broken = model(|_, _| Ok(ImageResult::default())).with_adapters(adapters).serve(
        ImageServiceOptions {
            model_id: "image-test".into(),
            loras: ImageLoraOptions {
                files: files(&[("broken", "/x/broken.safetensors")]),
                defaults: Vec::new(),
            },
            ..ImageServiceOptions::default()
        },
    );
    assert_eq!(
        broken.err().expect("refused").message(),
        "/x/broken.safetensors: invalid safetensors file"
    );

    for options in [
        (files(&[("a b", "/x")]), vec![]),
        (files(&[("", "/x")]), vec![]),
        (files(&[(&"a".repeat(65), "/x")]), vec![]),
        (files(&[("a", "/x"), ("a", "/y")]), vec![]),
        (files(&[("a", "/x")]), vec![lora("b", 1.0)]),
        (files(&[("a", "/x")]), vec![lora("a", 1.0), lora("a", 2.0)]),
        (files(&[("a", "/x")]), vec![lora("a", 12.0)]),
    ] {
        let refused = model(|_, _| Ok(ImageResult::default())).serve(ImageServiceOptions {
            model_id: "image-test".into(),
            loras: ImageLoraOptions { files: options.0.clone(), defaults: options.1.clone() },
            ..ImageServiceOptions::default()
        });
        assert_eq!(
            refused.err().map(|e| e.kind()),
            Some(gufo_core::text::ErrorKind::InvalidArgument),
            "{options:?}"
        );
    }
}

/// Edit forms are read per RFC 7578 (Gufo #1176): `image[]` repeats, the
/// media type ignores case, and the API's own messages cover the
/// Content-Type, the boundary and more than 32 fields.
#[test]
fn edit_forms_follow_rfc_7578() {
    let service = Arc::new(
        model(|_, _| Ok(ImageResult { image: image(), ..ImageResult::default() }))
            .service("image-test"),
    );
    let edit = |content_type: &str, body: Vec<u8>| {
        let http = HttpRequest {
            method: "POST".into(),
            path: "/v1/images/edits".into(),
            headers: vec![("Content-Type".into(), content_type.into())],
            body,
            ..HttpRequest::default()
        };
        let response = handle_image_api_request(&http, &service).expect("handler");
        (response.status, String::from_utf8_lossy(&response.body).into_owned())
    };
    let fields = [("model", "image-test"), ("prompt", "edit"), ("size", "256x256")];
    let body = edit_body(&[image(), image()], &fields);
    let (status, text) = edit("Multipart/Form-Data; boundary=\"boundary\"", body.clone());
    assert_eq!(status, 200, "{text}");
    let names: Vec<String> = (0..32).map(|index| format!("x{index}")).collect();
    let many: Vec<(&str, &str)> = names.iter().map(|name| (name.as_str(), "v")).collect();
    let form = "multipart/form-data; boundary=boundary";
    for (content_type, body, message) in [
        ("application/json", body.clone(), "image edits require multipart/form-data"),
        ("multipart/form-data", body.clone(), "invalid multipart boundary"),
        (
            form,
            [b"preamble\r\n".as_slice(), &body].concat(),
            "multipart body has no opening boundary",
        ),
        (form, edit_body(&[image()], &many), "too many multipart fields"),
    ] {
        let (status, text) = edit(content_type, body);
        assert_eq!(status, 400, "{content_type}: {text}");
        assert!(text.contains(message), "{content_type}: {text}");
    }
}

/// A service whose runner records each request; `capabilities` as given.
fn recording(
    capabilities: ImageCapabilities,
) -> (Arc<ImageService>, Arc<Mutex<Option<ImageRequest>>>) {
    let captured: Arc<Mutex<Option<ImageRequest>>> = Arc::default();
    let seen = Arc::clone(&captured);
    let service = model(move |request, _| {
        *seen.lock().expect("requests") = Some(request.clone());
        Ok(ImageResult { image: image(), ..ImageResult::default() })
    })
    .with_capabilities(capabilities)
    .service("image-test");
    (Arc::new(service), captured)
}

const ALL: ImageCapabilities =
    ImageCapabilities { guidance: true, image_to_image: true, inpainting: true };

/// A multipart edit body with a `mask` upload before the `image` uploads.
fn masked_edit(images: &[Image], mask: &Image, fields: &[(&str, &str)]) -> Vec<u8> {
    let mut body = form("mask", std::slice::from_ref(mask), &[]);
    body.truncate(body.len() - b"--boundary--\r\n".len());
    body.extend(form("image", images, fields));
    body
}

/// `--steps-default` fills generations and edits that omit `steps`; a
/// request's own steps win, and without the option the checkpoint's default
/// applies (`TestStepsDefault`, Gufo #1860).
#[test]
fn steps_default_fills_requests_without_steps() {
    let seen: Arc<Mutex<Vec<ImageRequest>>> = Arc::default();
    let service = |steps_default| {
        let seen = Arc::clone(&seen);
        model(move |request, _| {
            seen.lock().expect("requests").push(request.clone());
            Ok(ImageResult { image: image(), ..ImageResult::default() })
        })
        .serve(ImageServiceOptions {
            model_id: "image-test".into(),
            steps_default,
            ..ImageServiceOptions::default()
        })
        .expect("service")
    };
    let steps = |service: &ImageService, request: &HttpRequest| {
        let response = handle_image_api_request(request, service).expect("handler");
        assert_eq!(response.status, 200, "{}", String::from_utf8_lossy(&response.body));
        seen.lock().expect("requests").last().expect("a generation").steps
    };
    let omitted =
        json_request("POST", "/v1/images/generations", r#"{"prompt":"cube","size":"256x256"}"#);
    let given = json_request(
        "POST",
        "/v1/images/generations",
        r#"{"prompt":"cube","size":"256x256","steps":30}"#,
    );
    let plain = service(0);
    assert_eq!(plain.steps_default(), 0, "no default without the option");
    assert_eq!(steps(&plain, &omitted), 0, "omitted steps keep the checkpoint's");
    assert_eq!(steps(&plain, &given), 30, "request steps forwarded");
    let tuned = service(20);
    assert_eq!(steps(&tuned, &omitted), 20, "default applies to generations");
    let edit = edit_request(edit_body(&[image()], &[("prompt", "a")]));
    assert_eq!(steps(&tuned, &edit), 20, "default applies to edits");
    assert_eq!(steps(&tuned, &given), 30, "request steps win over the default");
}

/// Gufo #1212's flat request fields of `model_test.cpp`: the same names on
/// JSON generations and multipart edits, as SDK `extra_body` sends them.
#[test]
fn flat_fields_and_start_images() {
    let (guided, captured) = recording(ALL);
    let take = || captured.lock().unwrap().take().expect("a generation");
    let generate = |body: &str| {
        handle_image_api_request(&json_request("POST", "/v1/images/generations", body), &guided)
            .expect("handler")
    };
    // Defaults stay the unguided full-strength generation.
    assert_eq!(generate(r#"{"prompt":"a red cube","size":"256x256","seed":1}"#).status, 200);
    let request = take();
    assert!(
        request.guidance_scale.is_none()
            && request.negative_prompt.is_empty()
            && request.strength == 1.0
            && request.init_image.is_none()
    );
    // Unknown members stay ignored, including the earlier nested form.
    assert_eq!(
        generate(
            r#"{"prompt":"a red cube","size":"256x256","negative_prompt":"blurry","guidance_scale":2.5,"cfg_scale":7,"gufo":{"guidance":9}}"#
        )
        .status,
        200
    );
    let request = take();
    assert!(request.guidance_scale == Some(2.5) && request.negative_prompt == "blurry");
    assert_eq!(generate(r#"{"prompt":"a red cube","negative_prompt":"blurry"}"#).status, 200);
    let request = take();
    assert!(request.guidance_scale.is_none() && request.negative_prompt == "blurry");
    // A base64 start image on generations; size auto keeps its canvas.
    let encoded = encoded(&image());
    for source in [encoded.clone(), format!("data:image/png;base64,{encoded}")] {
        let response =
            generate(&format!(r#"{{"prompt":"a red cube","strength":0.5,"image":"{source}"}}"#));
        assert_eq!(response.status, 200, "{source}");
        let request = take();
        assert!(
            request.strength == 0.5
                && request.init_image.as_ref().map(|i| &i.rgba) == Some(&image().rgba)
                && request.images.is_empty()
        );
        // A 2x2 start image rounds to the smallest 32-pixel canvas.
        assert!(request.width == 32 && request.height == 32);
    }
    // At full strength the start image still sets the canvas.
    assert_eq!(
        generate(&format!(
            r#"{{"prompt":"a","image":"{}"}}"#,
            image_fixture::encoded(&image_fixture::sized(100, 60))
        ))
        .status,
        200
    );
    let request = take();
    assert!(request.width == 96 && request.height == 64 && request.init_image.is_some());
    for (body, message) in [
        (r#"{"prompt":"a","guidance_scale":"2"}"#, "guidance_scale must be a number from 0 to 100"),
        (r#"{"prompt":"a","guidance_scale":-1}"#, "guidance_scale must be a number from 0 to 100"),
        (r#"{"prompt":"a","guidance_scale":101}"#, "guidance_scale must be a number from 0 to 100"),
        (r#"{"prompt":"a","negative_prompt":3}"#, "negative_prompt must be a string"),
        (r#"{"prompt":"a","strength":0.5}"#, "strength below 1 requires an input image"),
        (r#"{"prompt":"a","strength":0}"#, "strength must be a number from 0.01 to 1"),
        (
            r#"{"prompt":"a","strength":0.5,"image":"https://example.com/x.png"}"#,
            "image must be base64 or a data URL",
        ),
        (
            r#"{"prompt":"a","strength":0.5,"image":"not base64"}"#,
            "image must be base64 or a data URL",
        ),
        (r#"{"prompt":"a","image":7}"#, "image must be base64 or a data URL"),
    ] {
        let response = generate(body);
        assert_eq!(response.status, 400, "{body}");
        assert_eq!(openai_message(&response.body), message, "{body}");
    }
    assert!(captured.lock().unwrap().is_none());

    // Multipart: with strength below 1 the first uploaded image is the
    // start image; scalar fields arrive as plain form fields.
    let edit = |images: usize, fields: &[(&str, &str)]| {
        handle_image_api_request(
            &edit_request(form("image", &vec![image(); images], fields)),
            &guided,
        )
        .expect("handler")
    };
    let response = edit(
        1,
        &[
            ("prompt", "a red cube"),
            ("size", "256x256"),
            ("strength", "0.5"),
            ("guidance_scale", "3"),
            ("negative_prompt", "blurry"),
            ("style", "vivid"),
        ],
    );
    assert_eq!(response.status, 200);
    let request = take();
    assert!(
        request.strength == 0.5
            && request.init_image.is_some()
            && request.images.is_empty()
            && request.guidance_scale == Some(3.0)
            && request.negative_prompt == "blurry"
            && request.width == 256
    );
    // At full strength the image stays a reference.
    let response = edit(1, &[("prompt", "a red cube"), ("size", "256x256"), ("strength", "1")]);
    assert_eq!(response.status, 200);
    let request = take();
    assert!(request.images.len() == 1 && request.init_image.is_none());
    // Start image and references together: below full strength the first
    // image starts the denoise, the others stay references, and size auto
    // keeps the start image's canvas.
    let response = edit(3, &[("prompt", "a"), ("strength", "0.6"), ("negative_prompt", "blurry")]);
    assert_eq!(response.status, 200);
    let request = take();
    assert!(
        request.strength == 0.6
            && request.init_image.is_some()
            && request.images.len() == 2
            && request.width == 32
            && request.height == 32
            && request.negative_prompt == "blurry"
    );
    assert_eq!(edit(0, &[("prompt", "a"), ("strength", "0.5")]).status, 400);
    assert_eq!(edit(1, &[("prompt", "a"), ("guidance_scale", "x")]).status, 400);
    assert!(captured.lock().unwrap().is_none());

    // With a mask (Gufo #2081) the first upload is the start image at full
    // strength too; transparent mask pixels repaint (255 - alpha).
    let masked = |images: &[Image], mask: &Image| {
        handle_image_api_request(
            &edit_request(masked_edit(images, mask, &[("prompt", "a"), ("size", "256x256")])),
            &guided,
        )
        .expect("handler")
    };
    let response = masked(&[image(), image()], &image());
    assert_eq!(response.status, 200, "{}", String::from_utf8_lossy(&response.body));
    let request = take();
    let mask = request.mask.as_ref().expect("a mask");
    assert!(
        request.strength == 1.0
            && request.init_image.as_ref().map(|i| &i.rgba) == Some(&image().rgba)
            && request.images.len() == 1
            && (mask.width, mask.height) == (2, 2)
            && mask.values == [0, 127, 255, 0]
    );
    for (mask, message) in [
        (image_fixture::sized(4, 2), "mask must have the start image's size (2x2)"),
        (
            Image { width: 2, height: 2, rgba: vec![255; 16] },
            "mask selects no pixels to repaint (transparent pixels on /v1/images/edits; white \
             pixels on img2img, black with inpainting_mask_invert)",
        ),
    ] {
        let response = masked(&[image()], &mask);
        assert_eq!(response.status, 400);
        assert_eq!(openai_message(&response.body), message);
    }
    assert!(captured.lock().unwrap().is_none());
}

/// A runner without the capabilities refuses the fields instead of
/// dropping them (Gufo `ImageService::Validate`); one that runs out of
/// device memory answers 503.
#[test]
fn capability_refusals_and_resource_errors() {
    let (plain, captured) = recording(ImageCapabilities::default());
    let response = handle_image_api_request(
        &edit_request(edit_body(&[image()], &[("prompt", "a"), ("strength", "0.5")])),
        &plain,
    )
    .expect("handler");
    assert_eq!(response.status, 400);
    assert_eq!(
        openai_message(&response.body),
        "model image-test does not support image to image (strength)"
    );
    for body in
        [r#"{"prompt":"a","negative_prompt":"blurry"}"#, r#"{"prompt":"a","guidance_scale":2}"#]
    {
        let response =
            handle_image_api_request(&json_request("POST", "/v1/images/generations", body), &plain)
                .expect("handler");
        assert_eq!(response.status, 400, "{body}");
        assert_eq!(
            openai_message(&response.body),
            "model image-test does not support negative_prompt or guidance_scale"
        );
    }
    assert!(captured.lock().unwrap().is_none());
    let unguided = json_request(
        "POST",
        "/v1/images/generations",
        r#"{"prompt":"a","guidance_scale":1,"size":"256x256"}"#,
    );
    assert_eq!(handle_image_api_request(&unguided, &plain).expect("handler").status, 200);
    // Without image to image a start image still sets the canvas.
    let canvas = json_request(
        "POST",
        "/v1/images/generations",
        &format!(r#"{{"prompt":"a","image":"{}"}}"#, encoded(&image())),
    );
    assert_eq!(handle_image_api_request(&canvas, &plain).expect("handler").status, 200);
    assert_eq!(plain.capabilities(), ImageCapabilities::default());
    let response = handle_image_api_request(
        &edit_request(masked_edit(&[image()], &image(), &[("prompt", "a")])),
        &plain,
    )
    .expect("handler");
    assert_eq!(response.status, 400);
    assert_eq!(
        openai_message(&response.body),
        "model image-test does not support inpainting (mask)"
    );

    let exhausted = model(|_, _| Err(ImageError::Resource("out of GPU memory".into())))
        .with_capabilities(ALL)
        .service("image-test");
    let refused = handle_image_api_request(&unguided, &exhausted).expect("handler");
    assert!(refused.status == 503 && refused.reason == "Service Unavailable");
    let body = gufo_core::json::parse(&refused.body).expect("JSON");
    let error = body.find("error").expect("error");
    assert_eq!(error.member_str("message", ""), "out of GPU memory");
    assert_eq!(error.member_str("code", ""), "insufficient_gpu_memory");
    assert_eq!(error.member_str("type", ""), "server_error");
}

/// The `event=generated` line names the start image, its strength and the
/// guidance scale: the request's, else the one the runner applied.
#[test]
fn generated_log_names_start_image_and_guidance() {
    let reported = Arc::new(AtomicBool::new(true));
    let reports = Arc::clone(&reported);
    let service = model(move |request, _| {
        let mut result = ImageResult { image: image(), ..ImageResult::default() };
        result.metrics.steps = 40;
        if reports.load(Ordering::SeqCst) {
            result.metrics.guidance_scale = Some(request.guidance_scale.unwrap_or(1.0));
        }
        Ok(result)
    })
    .with_capabilities(ALL)
    .service("image-test");
    let log = |body: &str| {
        let (response, lines) = logging::capture_at(logging::LogLevel::Info, || {
            handle_image_api_request(
                &json_request("POST", "/v1/images/generations", body),
                &service,
            )
            .expect("handler")
        });
        assert_eq!(response.status, 200, "{body}");
        lines
    };
    let lines = log(&format!(
        r#"{{"prompt":"a","seed":7,"strength":0.5,"guidance_scale":2.5,"image":"{}"}}"#,
        encoded(&image())
    ));
    assert!(
        lines.contains(
            "request=r1 event=generated mode=generate seed=7 size=32x32 references=0 \
             steps=40 init_image=2x2 strength=0.5 guidance_scale=2.5 prompt_ms=0"
        ),
        "{lines}"
    );
    let lines = log(r#"{"prompt":"a","seed":7,"size":"256x256"}"#);
    assert!(lines.contains("references=0 steps=40 guidance_scale=1 prompt_ms=0"), "{lines}");
    reported.store(false, Ordering::SeqCst);
    let lines = log(r#"{"prompt":"a","seed":7,"size":"256x256"}"#);
    assert!(lines.contains("steps=40 prompt_ms=0"), "{lines}");
}

/// `ImageRunner::DeviceLost` reaches the service.
#[test]
fn device_lost_comes_from_the_runner() {
    let lost = Arc::new(AtomicBool::new(false));
    let probe = Arc::clone(&lost);
    let service = model(|_, _| Ok(ImageResult::default())).service("image-test");
    assert!(!service.device_lost());
    let service = model(|_, _| Ok(ImageResult::default()))
        .with_device_lost(move || probe.load(Ordering::SeqCst))
        .service("image-test");
    assert!(!service.device_lost());
    lost.store(true, Ordering::SeqCst);
    assert!(service.device_lost());
}

/// The service serves the operator's ID, else the model's, and accepts the
/// names the model declares without listing them.
#[test]
fn the_public_id_comes_from_the_operator_or_the_model() {
    let service = |declared: &str, aliases: &[&str], operator: &str| {
        let options =
            ImageServiceOptions { model_id: operator.into(), ..ImageServiceOptions::default() };
        model(|_, _| Ok(ImageResult::default()))
            .named(declared, aliases)
            .serve(options)
            .expect("service")
    };
    assert_eq!(service("Qwen-Image-2.1", &[], "").model_id(), "Qwen-Image-2.1");
    assert_eq!(service("Qwen-Image-2.1", &[], "image").model_id(), "image");
    assert_eq!(service("other-image", &[], "").model_id(), "other-image");
    let family = service("Qwen-Image-2.1", &["qwen-image"], "");
    assert!(family.serves_model("Qwen-Image-2.1") && family.serves_model("qwen-image"));
    assert!(!family.serves_model("other") && family.model_aliases().is_empty());
}

/// A model that admits requests itself takes two at once, where the service
/// admits any other one at a time.
#[test]
fn a_concurrent_model_admits_requests_itself() {
    let together = |concurrent: bool| {
        let inside = Arc::new(AtomicU64::new(0));
        let peak = Arc::new(AtomicU64::new(0));
        let (i, p) = (Arc::clone(&inside), Arc::clone(&peak));
        let fake = model(move |_, _| {
            p.fetch_max(i.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            let deadline = Instant::now() + Duration::from_millis(500);
            while p.load(Ordering::SeqCst) < 2 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            i.fetch_sub(1, Ordering::SeqCst);
            Ok(ImageResult { image: image(), ..ImageResult::default() })
        });
        let service = if concurrent { fake.concurrent() } else { fake }.service("image-test");
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| assert!(service.generate(&ImageRequest::default(), None).is_ok()));
            }
        });
        peak.load(Ordering::SeqCst)
    };
    assert_eq!(together(true), 2);
    assert_eq!(together(false), 1);
}
