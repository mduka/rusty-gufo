//! Port of the image-API cases of `tests/models/qwen_image_21/model_test.cpp`
//! with a fake runner and codec; the tokenizer, PNG round trip, Lanczos
//! resize and flow schedule cases test the model and stay with it.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use gufo_core::text::{Error, Result};
use gufo_serve::http::HttpRequest;
use gufo_serve::image_api::{
    Image, ImageCodec, ImageLora, ImageLoraInfo, ImageLoraOptions, ImageLoras, ImageRequest,
    ImageResult, ImageService, handle_image_api_request, handle_image_loras_request,
};

/// `FAKEIMG`, width and height (u32 little-endian), then RGBA.
struct FakeCodec;

const MAGIC: &[u8] = b"FAKEIMG";

impl ImageCodec for FakeCodec {
    fn decode(&self, bytes: &[u8]) -> Result<Image> {
        let header = MAGIC.len() + 8;
        if bytes.len() < header || !bytes.starts_with(MAGIC) {
            return Err(Error::invalid("cannot decode PNG image"));
        }
        let word = |offset: usize| {
            let mut b = [0; 4];
            b.copy_from_slice(&bytes[offset..offset + 4]);
            u32::from_le_bytes(b)
        };
        let (width, height) = (word(MAGIC.len()), word(MAGIC.len() + 4));
        let rgba = bytes[header..].to_vec();
        if rgba.len() != width as usize * height as usize * 4 {
            return Err(Error::invalid("invalid PNG image data"));
        }
        Ok(Image {
            width: width as i32,
            height: height as i32,
            rgba,
        })
    }

    fn encode_png(&self, image: &Image) -> Result<Vec<u8>> {
        let mut bytes = MAGIC.to_vec();
        bytes.extend_from_slice(&(image.width as u32).to_le_bytes());
        bytes.extend_from_slice(&(image.height as u32).to_le_bytes());
        bytes.extend_from_slice(&image.rgba);
        Ok(bytes)
    }
}

fn image() -> Image {
    Image {
        width: 2,
        height: 2,
        rgba: vec![
            255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 0, 127, 63, 21, 255,
        ],
    }
}

#[test]
fn image_service_contracts() {
    let calls = Arc::new(AtomicU64::new(0));
    let counter = calls.clone();
    let service = Arc::new(
        ImageService::new(
            "image-test",
            Box::new(move |request, _| {
                let call = counter.fetch_add(1, Ordering::SeqCst) + 1;
                assert_eq!(request.prompt, "a red cube");
                assert!(request.width == 256 && request.height == 256);
                assert_eq!(request.seed, call + 40);
                Ok(ImageResult {
                    image: image(),
                    ..ImageResult::default()
                })
            }),
            Arc::new(FakeCodec),
        )
        .expect("service"),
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
            handle_image_api_request(&http, &service)
                .expect("handler")
                .status,
            400,
            "{body}"
        );
    }
    http.body = br#"{"prompt":"a red cube","model":"unknown"}"#.to_vec();
    assert_eq!(
        handle_image_api_request(&http, &service)
            .expect("handler")
            .status,
        404
    );

    http.path = "/v1/images/edits".into();
    http.headers = vec![(
        "Content-Type".into(),
        "multipart/form-data; boundary=\"boundary\"".into(),
    )];
    let png = FakeCodec.encode_png(&image()).expect("encode");
    let mut body =
        b"--boundary\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"x.png\"\r\n\
                     Content-Type: image/png\r\n\r\n"
            .to_vec();
    body.extend_from_slice(&png);
    for (name, value) in [
        ("model", "image-test"),
        ("prompt", "a red cube"),
        ("size", "256x256"),
        ("seed", "43"),
    ] {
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
        handle_image_api_request(&http, &service)
            .expect("handler")
            .status
            == 200
            && calls.load(Ordering::SeqCst) == 3
    );
    http.body.truncate(http.body.len() - 8);
    assert_eq!(
        handle_image_api_request(&http, &service)
            .expect("handler")
            .status,
        400
    );
}

#[test]
fn methods_and_failures() {
    let service = Arc::new(
        ImageService::new(
            "image-test",
            Box::new(|_, _| Err(Error::runtime("device lost"))),
            Arc::new(FakeCodec),
        )
        .expect("service"),
    );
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
        ImageService::new(
            "",
            Box::new(|_, _| Err(Error::runtime("x"))),
            Arc::new(FakeCodec)
        )
        .is_err()
    );
}

/// Gufo 0.34.0's wording for a refused background (Gufo #1050).
#[test]
fn background_error_uses_gufo_wording() {
    let service = Arc::new(
        ImageService::new(
            "image-test",
            Box::new(|_, _| {
                Ok(ImageResult {
                    image: image(),
                    ..ImageResult::default()
                })
            }),
            Arc::new(FakeCodec),
        )
        .expect("service"),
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

/// A multipart edit body with `images` (FakeCodec) and form `fields`.
fn edit_body(images: &[Image], fields: &[(&str, &str)]) -> Vec<u8> {
    let mut body = Vec::new();
    for image in images {
        body.extend_from_slice(
            b"--boundary\r\nContent-Disposition: form-data; name=\"image[]\"; \
              filename=\"reference.png\"\r\nContent-Type: image/png\r\n\r\n",
        );
        body.extend_from_slice(&FakeCodec.encode_png(image).expect("encode"));
        body.extend_from_slice(b"\r\n");
    }
    for (name, value) in fields {
        body.extend_from_slice(
            format!(
                "--boundary\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(b"--boundary--\r\n");
    body
}

/// Turbo (Gufo #784): omitted steps reach the runner as 0, which owns the
/// checkpoint default and refuses other counts, for generation and edits.
#[test]
fn turbo_steps_are_resolved_by_the_runner() {
    let seen: Arc<Mutex<Vec<ImageRequest>>> = Arc::default();
    let captured = Arc::clone(&seen);
    let service = Arc::new(
        ImageService::new(
            "turbo-test",
            Box::new(move |request, _| {
                // Qwen-Image-2.1-Turbo's ResolveSteps.
                let steps = if request.steps == 0 { 8 } else { request.steps };
                if steps != 8 {
                    return Err(Error::invalid(
                        "Qwen-Image-2.1-Turbo requires its fixed eight-step schedule",
                    ));
                }
                captured.lock().unwrap().push(ImageRequest {
                    steps,
                    ..request.clone()
                });
                Ok(ImageResult {
                    image: image(),
                    ..ImageResult::default()
                })
            }),
            Arc::new(FakeCodec),
        )
        .expect("service"),
    );
    let mut http = HttpRequest {
        method: "POST".into(),
        path: "/v1/images/generations".into(),
        headers: vec![("Content-Type".into(), "application/json".into())],
        ..HttpRequest::default()
    };
    let status = |http: &HttpRequest| {
        handle_image_api_request(http, &service)
            .expect("handler")
            .status
    };
    for body in [
        r#"{"prompt":"cube","size":"256x256"}"#,
        r#"{"prompt":"cube","steps":8,"size":"256x256"}"#,
    ] {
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
    http.headers = vec![(
        "Content-Type".into(),
        "multipart/form-data; boundary=boundary".into(),
    )];
    let mask = Image {
        width: 2,
        height: 2,
        rgba: vec![
            255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255,
        ],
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
}

/// Records every registration; reports a fixed active set.
struct FakeLoras {
    added: Mutex<Vec<(String, PathBuf)>>,
    active: Vec<ImageLora>,
}

impl ImageLoras for FakeLoras {
    fn add_lora(&self, name: &str, path: &Path) -> Result<ImageLoraInfo> {
        if name == "broken" {
            return Err(Error::runtime(format!(
                "{}: invalid safetensors file",
                path.display()
            )));
        }
        self.added
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((name.to_owned(), path.to_owned()));
        Ok(ImageLoraInfo {
            format: "peft+alpha".into(),
            targets: 7,
            min_rank: 4,
            max_rank: 16,
        })
    }

    fn active_loras(&self) -> Vec<ImageLora> {
        self.active.clone()
    }
}

fn lora(name: &str, scale: f32) -> ImageLora {
    ImageLora {
        name: name.into(),
        scale,
    }
}

fn files(entries: &[(&str, &str)]) -> Vec<(String, PathBuf)> {
    entries
        .iter()
        .map(|(name, path)| ((*name).to_owned(), PathBuf::from(path)))
        .collect()
}

/// The adapter cases of Gufo #861's `model_test.cpp`: the `loras` field in
/// JSON and edit forms, defaults, limits, and `GET /sdapi/v1/loras`.
#[test]
fn lora_selection_and_listing() {
    let seen: Arc<Mutex<Vec<ImageLora>>> = Arc::default();
    let captured = Arc::clone(&seen);
    let service = Arc::new(
        ImageService::new(
            "image-test",
            Box::new(move |request, _| {
                *captured.lock().unwrap() = request.loras.clone();
                Ok(ImageResult {
                    image: image(),
                    ..ImageResult::default()
                })
            }),
            Arc::new(FakeCodec),
        )
        .expect("service")
        // Without a model every adapter is registered unread.
        .with_loras(
            ImageLoraOptions {
                files: files(&[
                    ("style", "/nonexistent/style.safetensors"),
                    ("ink", "/x/ink.safetensors"),
                ]),
                defaults: vec![lora("style", 0.8)],
            },
            None,
        )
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
            if loras.is_empty() {
                String::new()
            } else {
                format!(r#","loras":{loras}"#)
            }
        )
        .into_bytes();
        handle_image_api_request(&http, &service)
            .expect("handler")
            .status
    };
    assert_eq!(generate(""), 200);
    assert_eq!(*seen.lock().unwrap(), [lora("style", 0.8)]);
    assert_eq!(generate("[]"), 200);
    assert!(seen.lock().unwrap().is_empty());
    assert_eq!(
        generate(r#"[{"name":"ink","scale":0.8},{"name":"style"}]"#),
        200
    );
    assert_eq!(
        *seen.lock().unwrap(),
        [lora("ink", 0.8), lora("style", 1.0)]
    );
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
        ImageService::new(
            "image-test",
            Box::new(|_, _| Ok(ImageResult::default())),
            Arc::new(FakeCodec),
        )
        .expect("service")
        .with_loras(
            ImageLoraOptions {
                files: names
                    .iter()
                    .map(|name| {
                        (
                            name.clone(),
                            PathBuf::from(format!("/x/{name}.safetensors")),
                        )
                    })
                    .collect(),
                defaults: Vec::new(),
            },
            None,
        )
        .expect("loras"),
    );
    let many: Vec<String> = names
        .iter()
        .map(|name| format!(r#"{{"name":"{name}"}}"#))
        .collect();
    http.body = format!(r#"{{"prompt":"a red cube","loras":[{}]}}"#, many.join(",")).into_bytes();
    assert!(message(&http, &capped).contains("at most 16"));

    // Multipart edits carry `loras` as a JSON field.
    http.path = "/v1/images/edits".into();
    http.headers = vec![(
        "Content-Type".into(),
        "multipart/form-data; boundary=\"boundary\"".into(),
    )];
    http.body = edit_body(
        &[image()],
        &[
            ("prompt", "a red cube"),
            ("size", "256x256"),
            ("loras", r#"[{"name":"ink","scale":-0.25}]"#),
        ],
    );
    assert_eq!(
        handle_image_api_request(&http, &service)
            .expect("handler")
            .status,
        200
    );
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
    assert_eq!(
        style.find("default_scale").expect("scale").as_double(0.0),
        0.8
    );
    assert!(ink.find("default_scale").expect("scale").is_null());
    // Without a model nothing is merged.
    assert!(style.find("active_scale").expect("scale").is_null());
    assert!(ink.find("active_scale").expect("scale").is_null());
    http.method = "POST".into();
    assert_eq!(handle_image_loras_request(&http, &service).status, 400);
}

/// A model registers every startup adapter (its errors stop the service),
/// reports its active set, and adapters sharing a file name keep unique
/// selection paths with their full paths shown, as in stable-diffusion.cpp.
#[test]
fn lora_registration_and_shared_file_names() {
    let adapters = Arc::new(FakeLoras {
        added: Mutex::default(),
        active: vec![lora("b", 0.3)],
    });
    let service = ImageService::new(
        "image-test",
        Box::new(|_, _| Ok(ImageResult::default())),
        Arc::new(FakeCodec),
    )
    .expect("service")
    .with_loras(
        ImageLoraOptions {
            files: files(&[
                ("a", "/x/one/lora.safetensors"),
                ("b", "/x/two/lora.safetensors"),
                ("c", "/x/c.safetensors"),
            ]),
            defaults: Vec::new(),
        },
        Some(adapters.clone() as Arc<dyn ImageLoras>),
    )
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
    let active = |i: usize| {
        shared.items()[i]
            .find("active_scale")
            .expect("scale")
            .clone()
    };
    assert!(active(0).is_null());
    assert_eq!(active(1).as_double(0.0), 0.3);

    let broken = ImageService::new(
        "image-test",
        Box::new(|_, _| Ok(ImageResult::default())),
        Arc::new(FakeCodec),
    )
    .expect("service")
    .with_loras(
        ImageLoraOptions {
            files: files(&[("broken", "/x/broken.safetensors")]),
            defaults: Vec::new(),
        },
        Some(adapters as Arc<dyn ImageLoras>),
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
        let refused = ImageService::new(
            "image-test",
            Box::new(|_, _| Ok(ImageResult::default())),
            Arc::new(FakeCodec),
        )
        .expect("service")
        .with_loras(
            ImageLoraOptions {
                files: options.0.clone(),
                defaults: options.1.clone(),
            },
            None,
        );
        assert_eq!(
            refused.err().map(|e| e.kind()),
            Some(gufo_core::text::ErrorKind::InvalidArgument),
            "{options:?}"
        );
    }
}
