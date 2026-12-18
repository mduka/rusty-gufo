//! Compares the image handlers, whose bodies the Rust decoder
//! (gufo-image-request) reads, with frozen copies of the handlers it replaced
//! (`image_api_reference`, `sdapi_reference`), as Gufo 0.39.0's
//! tests/serving/api/image_request_test.cpp does. Each request runs on both,
//! each with its own service and recording runner under the same setting;
//! the responses (status, reason, headers, body) and every image request each
//! runner received must match. Bodies come from seeded pools of valid members
//! per setting, seeded mutations and fixed edge cases; images use the tests'
//! fake codec, and the bodies are drawn with the shared mt19937_64 and a
//! plain Fisher-Yates shuffle, not libstdc++'s. Random seeds are compared by
//! rerunning accepted requests. The crate's tests cover the decoder's own
//! edges.

#![allow(clippy::unwrap_used)]

#[allow(dead_code)]
mod body_mutations;
mod image_api_reference;
mod image_fixture;
mod sdapi_reference;

use std::sync::{Arc, Mutex};
use std::time::Instant;

use gufo_core::text::Error;
use gufo_ext_image::{
    Image, ImageCapabilities, ImageError, ImageLora, ImageMetrics, ImageRequest, ImageResult,
};
use gufo_serve::http::{HttpRequest, HttpResponse};
use gufo_serve::image_api::{
    ImageLoraOptions, ImageService, ImageServiceOptions, MAX_IMAGE_SEED, handle_image_api_request,
};
use gufo_serve::logging::{self, LogLevel};
use gufo_serve::sdapi::handle_sdapi_request;

use body_mutations::{Random, printable};
use image_fixture::{FakeCodec, model};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Endpoint {
    Generations,
    Edits,
    Txt2img,
    Img2img,
}

const ENDPOINTS: [Endpoint; 4] =
    [Endpoint::Generations, Endpoint::Edits, Endpoint::Txt2img, Endpoint::Img2img];
const ENDPOINT_NAMES: [&str; 4] = ["generations", "edits", "txt2img", "img2img"];
const PATHS: [&str; 4] =
    ["/v1/images/generations", "/v1/images/edits", "/sdapi/v1/txt2img", "/sdapi/v1/img2img"];
const BOUNDARY: &str = "gufoB";

/// Gufo's settings without its `edits` and `transparent_background`
/// capabilities, which every runner here has.
struct Setting {
    name: &'static str,
    capabilities: ImageCapabilities,
    loras: bool,
    defaults: bool,
}

const SETTINGS: [Setting; 3] = [
    Setting {
        name: "full",
        capabilities: ImageCapabilities { guidance: true, image_to_image: true, inpainting: false },
        loras: true,
        defaults: true,
    },
    Setting {
        name: "plain",
        capabilities: ImageCapabilities {
            guidance: false,
            image_to_image: false,
            inpainting: false,
        },
        loras: false,
        defaults: false,
    },
    Setting {
        name: "shared",
        capabilities: ImageCapabilities {
            guidance: true,
            image_to_image: false,
            inpainting: false,
        },
        loras: true,
        defaults: false,
    },
];

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(1_469_598_103_934_665_603u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(1_099_511_628_211)
    })
}

fn image_text(image: &Image) -> String {
    format!("{}x{}:{}", image.width, image.height, fnv(&image.rgba))
}

/// Every image request field, floats as bits.
fn describe(request: &ImageRequest) -> String {
    let mut out = format!(
        "prompt={} negative={} size={}x{} steps={} seed={} strength={}",
        printable(request.prompt.as_bytes(), 400),
        printable(request.negative_prompt.as_bytes(), 400),
        request.width,
        request.height,
        request.steps,
        request.seed,
        request.strength.to_bits()
    );
    out.push_str(" guidance=");
    match request.guidance_scale {
        Some(scale) => out.push_str(&scale.to_bits().to_string()),
        None => out.push_str("none"),
    }
    for lora in &request.loras {
        out.push_str(&format!(" lora={}:{}", lora.name, lora.scale.to_bits()));
    }
    for image in &request.images {
        out.push_str(&format!(" image={}", image_text(image)));
    }
    if let Some(init) = &request.init_image {
        out.push_str(&format!(" init={}", image_text(init)));
    }
    if let Some(mask) = &request.mask {
        out.push_str(&format!(" mask={}x{}:{}", mask.width, mask.height, fnv(&mask.values)));
    }
    out
}

type Recorder = Arc<Mutex<Vec<ImageRequest>>>;

fn service(setting: &Setting, recorder: &Recorder) -> ImageService {
    let mut loras = ImageLoraOptions::default();
    if setting.loras {
        loras.files = vec![
            ("clay".into(), "/x/clay.safetensors".into()),
            ("ink".into(), "/a/style.safetensors".into()),
            ("ink2".into(), "/b/style.safetensors".into()),
        ];
        if setting.defaults {
            loras.defaults = vec![ImageLora { name: "clay".into(), scale: 0.5 }];
        }
    }
    let recorder = recorder.clone();
    model(move |request: &ImageRequest, _| {
        if request.prompt == "oom" {
            return Err(ImageError::Resource("does not fit now".into()));
        }
        if request.prompt == "fail" {
            return Err(Error::runtime("runner failed").into());
        }
        recorder.lock().unwrap().push(request.clone());
        Ok(ImageResult {
            image: Image { width: 1, height: 1, rgba: vec![9, 8, 7, 200] },
            metrics: ImageMetrics {
                total_ms: 12.0,
                steps: if request.steps != 0 { request.steps } else { 40 },
                guidance_scale: Some(request.guidance_scale.unwrap_or(2.5)),
                ..ImageMetrics::default()
            },
        })
    })
    .with_capabilities(setting.capabilities)
    .serve(ImageServiceOptions {
        model_id: "Qwen-Image-2.1".into(),
        model_aliases: vec!["qwen-image".into()],
        loras,
        ..ImageServiceOptions::default()
    })
    .unwrap()
}

struct Side {
    service: ImageService,
    recorder: Recorder,
}

type Handle = fn(&HttpRequest, &ImageService) -> Result<HttpResponse, String>;

fn old_openai(request: &HttpRequest, service: &ImageService) -> Result<HttpResponse, String> {
    image_api_reference::handle_image_api_request(request, service)
        .map_err(|error| error.message().to_owned())
}

fn new_openai(request: &HttpRequest, service: &ImageService) -> Result<HttpResponse, String> {
    handle_image_api_request(request, service).map_err(|error| error.message().to_owned())
}

fn old_sdapi(request: &HttpRequest, service: &ImageService) -> Result<HttpResponse, String> {
    Ok(sdapi_reference::handle_sdapi_request(request, service))
}

fn new_sdapi(request: &HttpRequest, service: &ImageService) -> Result<HttpResponse, String> {
    Ok(handle_sdapi_request(request, service))
}

#[derive(Default)]
struct Outcome {
    response: String,
    requests: Vec<String>,
    seed: u64,
    status: u16,
}

#[derive(Default)]
struct Totals {
    cases: [[usize; 4]; 3],
    accepted: [[usize; 4]; 3],
    differences: usize,
    seconds: [f64; 2],
}

fn run(
    handle: Handle,
    side: &Side,
    request: &HttpRequest,
    totals: &mut Totals,
    path: usize,
) -> Outcome {
    side.recorder.lock().unwrap().clear();
    let mut outcome = Outcome::default();
    let start = Instant::now();
    match handle(request, &side.service) {
        Ok(response) => {
            outcome.status = response.status;
            outcome.response = format!("{} {}", response.status, response.reason);
            for (name, value) in &response.headers {
                outcome.response.push_str(&format!(" [{name}: {value}]"));
            }
            let mut body = String::from_utf8_lossy(&response.body).into_owned();
            const CREATED: &str = "\"created\":";
            if let Some(at) = body.find(CREATED) {
                let digits = at + CREATED.len();
                let end = body[digits..]
                    .find(|c: char| !c.is_ascii_digit())
                    .map_or(body.len(), |n| digits + n);
                body.replace_range(digits..end, "0");
            }
            outcome.response.push(' ');
            outcome.response.push_str(&body);
        }
        Err(message) => outcome.response = format!("escaped: {message}"),
    }
    totals.seconds[path] += start.elapsed().as_secs_f64();
    let seen = side.recorder.lock().unwrap();
    outcome.requests = seen.iter().map(describe).collect();
    if let Some(first) = seen.first() {
        outcome.seed = first.seed;
    }
    outcome
}

/// A drawn seed as S0, S1, ... in the response and requests.
fn normalize(outcome: &mut Outcome) {
    for i in (0..outcome.requests.len()).rev() {
        let seed = ((outcome.seed + i as u64) & MAX_IMAGE_SEED).to_string();
        let name = format!("S{i}");
        outcome.response = outcome.response.replace(&seed, &name);
        for request in &mut outcome.requests {
            *request = request.replace(&format!("seed={seed} "), &format!("seed={name} "));
        }
    }
}

struct Harness<'a> {
    setting: &'a Setting,
    index: usize,
    reference: Side,
    production: Side,
}

impl Harness<'_> {
    fn check(
        &self,
        totals: &mut Totals,
        endpoint: Endpoint,
        mut request: HttpRequest,
        label: &str,
    ) {
        request.request_id = "r1".into();
        let sdapi = matches!(endpoint, Endpoint::Txt2img | Endpoint::Img2img);
        let (old, now): (Handle, Handle) =
            if sdapi { (old_sdapi, new_sdapi) } else { (old_openai, new_openai) };
        let mut expected = run(old, &self.reference, &request, totals, 0);
        let mut actual = run(now, &self.production, &request, totals, 1);
        if expected.status == 200
            && actual.status == 200
            && !expected.requests.is_empty()
            && !actual.requests.is_empty()
            && expected.seed != actual.seed
        {
            // A drawn seed differs between the paths; each rerun must draw
            // another.
            if run(old, &self.reference, &request, totals, 0).seed != expected.seed {
                normalize(&mut expected);
            }
            if run(now, &self.production, &request, totals, 1).seed != actual.seed {
                normalize(&mut actual);
            }
        }
        let e = endpoint as usize;
        totals.cases[self.index][e] += 1;
        if expected.status == 200 {
            totals.accepted[self.index][e] += 1;
        }
        if expected.response == actual.response && expected.requests == actual.requests {
            return;
        }
        totals.differences += 1;
        if totals.differences <= 8 {
            println!(
                "DIFF {} {} {label}\n  body: {}\n  old: {}\n  new: {}",
                self.setting.name,
                ENDPOINT_NAMES[e],
                printable(&request.body, 400),
                printable(expected.response.as_bytes(), 400),
                printable(actual.response.as_bytes(), 400)
            );
            for i in 0..expected.requests.len().max(actual.requests.len()) {
                let side = |requests: &[String]| requests.get(i).cloned().unwrap_or("-".into());
                println!(
                    "  old[{i}]: {}\n  new[{i}]: {}",
                    side(&expected.requests),
                    side(&actual.requests)
                );
            }
        }
    }
}

fn post(endpoint: Endpoint, body: Vec<u8>, content_type: &str) -> HttpRequest {
    HttpRequest {
        method: "POST".into(),
        path: PATHS[endpoint as usize].into(),
        headers: vec![("Content-Type".into(), content_type.into())],
        body,
        ..HttpRequest::default()
    }
}

fn post_json(endpoint: Endpoint, body: impl Into<Vec<u8>>) -> HttpRequest {
    post(endpoint, body.into(), "application/json")
}

/// Images, encoded once by the fake codec.
fn png(width: i32, height: i32) -> Vec<u8> {
    let size = width as usize * height as usize * 4;
    let rgba = (0..size).map(|i| (i * 37 + width as usize) as u8).collect();
    FakeCodec.encode_png(&Image { width, height, rgba }).unwrap()
}

fn base64(bytes: &[u8]) -> String {
    gufo_base64::encode_to_string(bytes)
}

struct Fixtures {
    /// 64x48, 1x1, 80x112, 16x16, 33x100.
    valid: Vec<Vec<u8>>,
    /// A truncated image, a 7-byte blob.
    invalid: Vec<Vec<u8>>,
    /// JSON texts.
    inline_valid: Vec<String>,
    inline_invalid: Vec<String>,
}

fn fixtures() -> Fixtures {
    let valid: Vec<Vec<u8>> =
        [(64, 48), (1, 1), (80, 112), (16, 16), (33, 100)].map(|(w, h)| png(w, h)).into();
    let invalid = vec![valid[0][..valid[0].len() / 2].to_vec(), b"1234567".to_vec()];
    let mut inline_valid = Vec::new();
    for image in &valid {
        inline_valid.push(format!("\"{}\"", base64(image)));
        inline_valid.push(format!("\"data:image/png;base64,{}\"", base64(image)));
    }
    let inline_invalid = vec![
        format!("\"{}\"", base64(&invalid[0])),
        format!("\"{}\"", base64(&invalid[1])),
        format!("\"data:text/plain;base64,{}\"", base64(&valid[0])),
        "\"data:image/png;base64,!!!\"".into(),
        "\"!!not base64\"".into(),
        "\"https://example.com/cat.png\"".into(),
        "12".into(),
        "null".into(),
    ];
    Fixtures { valid, invalid, inline_valid, inline_invalid }
}

/// Members as (name, JSON text or form bytes).
type Members = Vec<(Vec<u8>, Vec<u8>)>;

fn member(name: &str, value: &str) -> (Vec<u8>, Vec<u8>) {
    (name.as_bytes().to_vec(), value.as_bytes().to_vec())
}

fn json(members: &Members) -> Vec<u8> {
    let mut out = b"{".to_vec();
    for (key, value) in members {
        out.extend_from_slice(if out.len() > 1 { b",\"" } else { b"\"" });
        out.extend_from_slice(key);
        out.extend_from_slice(b"\":");
        out.extend_from_slice(value);
    }
    out.push(b'}');
    out
}

fn form(parts: &Members) -> Vec<u8> {
    let mut out = Vec::new();
    for (name, content) in parts {
        out.extend_from_slice(
            format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"").as_bytes(),
        );
        out.extend_from_slice(name);
        out.push(b'"');
        if name.starts_with(b"image") {
            out.extend_from_slice(b"; filename=\"i.png\"");
        }
        out.extend_from_slice(b"\r\n\r\n");
        out.extend_from_slice(content);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    out
}

/// `form(parts)`, then an upload of `size` bytes and a prompt.
fn large_form(parts: &Members, size: usize) -> Vec<u8> {
    let mut out = form(parts);
    out.truncate(out.len() - BOUNDARY.len() - 6);
    out.extend_from_slice(
        format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"image\"; \
             filename=\"i.png\"\r\n\r\n"
        )
        .as_bytes(),
    );
    out.resize(out.len() + size, b'x');
    out.extend_from_slice(b"\r\n");
    out.extend_from_slice(&form(&vec![member("prompt", "a")]));
    out
}

fn form_type() -> String {
    format!("multipart/form-data; boundary={BOUNDARY}")
}

/// Form text fields hold text; the others JSON.
fn json_field(name: &[u8]) -> bool {
    [&b"n"[..], b"seed", b"steps", b"stream", b"loras", b"guidance_scale", b"strength"]
        .contains(&name)
}

fn unquote(value: &[u8]) -> Vec<u8> {
    if value.len() >= 2 && value[0] == b'"' && value[value.len() - 1] == b'"' {
        value[1..value.len() - 1].to_vec()
    } else {
        value.to_vec()
    }
}

struct Generator {
    random: Random,
}

impl Generator {
    fn pick<'v, T>(&mut self, values: &'v [T]) -> &'v T {
        &values[self.random.below(values.len())]
    }

    fn chance(&mut self, percent: usize) -> bool {
        self.random.below(100) < percent
    }

    fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            values.swap(i, self.random.below(i + 1));
        }
    }

    /// Adds `key` with one of `values` `percent` of the time.
    fn add(&mut self, m: &mut Members, key: &str, values: &[&str], percent: usize) {
        if self.chance(percent) {
            let value = *self.pick(values);
            m.push(member(key, value));
        }
    }

    /// A valid body for the setting, as members (JSON texts).
    fn valid(&mut self, setting: &Setting, endpoint: Endpoint, images: &Fixtures) -> Members {
        let caps = setting.capabilities;
        let mut m = Members::new();
        if matches!(endpoint, Endpoint::Generations | Endpoint::Edits) {
            self.add(
                &mut m,
                "prompt",
                &["\"a red fox\"", "\"\"", "\"caf\\u00e9 \\ud83d\\ude00\""],
                100,
            );
            self.add(&mut m, "model", &["\"Qwen-Image-2.1\"", "\"qwen-image\""], 30);
            self.add(&mut m, "response_format", &["\"b64_json\""], 20);
            self.add(&mut m, "output_format", &["\"png\""], 20);
            self.add(&mut m, "quality", &["\"auto\"", "\"standard\"", "\"high\""], 30);
            self.add(&mut m, "stream", &["false"], 20);
            self.add(&mut m, "user", &["\"u1\""], 20);
            self.add(&mut m, "background", &["\"auto\"", "\"opaque\"", "\"transparent\""], 40);
            if caps.guidance {
                self.add(&mut m, "negative_prompt", &["\"blurry\"", "\"\""], 40);
                self.add(&mut m, "guidance_scale", &["0", "4.5", "100", "1"], 40);
            } else {
                self.add(&mut m, "guidance_scale", &["0", "1"], 20);
            }
            let mut init = endpoint == Endpoint::Edits;
            if endpoint == Endpoint::Generations && self.chance(30) {
                let image = self.pick(&images.inline_valid).clone();
                m.push(member("image", &image));
                init = true;
            }
            if init && caps.image_to_image {
                self.add(&mut m, "strength", &["0.01", "0.5", "1"], 50);
            } else {
                self.add(&mut m, "strength", &["1"], 15);
            }
            self.add(&mut m, "size", &["\"auto\"", "\"512x512\"", "\"1024x768\"", "\"64x64\""], 50);
            self.add(&mut m, "steps", &["2", "20", "100"], 40);
            // Mostly given: a drawn seed reruns both paths.
            self.add(&mut m, "seed", &["0", "42", "9007199254740991"], 75);
            if setting.loras {
                self.add(
                    &mut m,
                    "loras",
                    &[
                        "[]",
                        r#"[{"name":"ink","scale":0.5}]"#,
                        r#"[{"name":"clay"},{"name":"ink2","scale":-2}]"#,
                    ],
                    40,
                );
            }
            self.add(&mut m, "n", &["1", "2"], 40);
        } else {
            self.add(&mut m, "prompt", &["\"a red fox\"", "\"caf\\u00e9\""], 100);
            if caps.guidance {
                self.add(&mut m, "negative_prompt", &["\"blurry\"", "\"\"", "null"], 40);
                self.add(&mut m, "cfg_scale", &["0", "4.5", "100", "null"], 40);
            } else {
                self.add(&mut m, "cfg_scale", &["0", "1", "null"], 20);
            }
            self.add(&mut m, "steps", &["2", "20", "100", "null"], 40);
            // Mostly given, as for OpenAI; negative seeds are drawn.
            self.add(
                &mut m,
                "seed",
                &["-1", "0", "42", "9007199254740991", "-9007199254740991"],
                75,
            );
            self.add(&mut m, "batch_size", &["1", "2"], 40);
            self.add(&mut m, "width", &["512", "768", "64", "null"], 40);
            self.add(&mut m, "height", &["512", "384", "64"], 40);
            self.add(&mut m, "sampler_name", &["\"Euler a\""], 20);
            if setting.loras {
                self.add(
                    &mut m,
                    "lora",
                    &[
                        "[]",
                        "null",
                        r#"[{"path":"clay.safetensors","multiplier":0.5}]"#,
                        r#"[{"path":"ink/style.safetensors"},{"path":"ink2/style.safetensors","multiplier":-1,"is_high_noise":false}]"#,
                        r#"[{"path":"clay.safetensors","is_high_noise":true},7]"#,
                        r#"[{"path":"ink2/style.safetensors","multiplier":0.25},{"path":"ink2/style.safetensors"}]"#,
                    ],
                    50,
                );
            }
            if endpoint == Endpoint::Img2img {
                let image = self.pick(&images.inline_valid).clone();
                m.push(member("init_images", &format!("[{image}]")));
                if caps.image_to_image {
                    self.add(
                        &mut m,
                        "denoising_strength",
                        &["0.3", "0.75", "1", "-1", "0", "null"],
                        60,
                    );
                } else {
                    self.add(&mut m, "denoising_strength", &["1", "2"], 100);
                }
            }
        }
        self.shuffle(&mut m);
        m
    }

    /// Numbers near each member's bounds.
    fn bounds(key: &str) -> Vec<&'static str> {
        let mut out = vec!["-0", "0.5", "9007199254740992", "1e2", "-1"];
        match key {
            "n" | "batch_size" => out.extend(["0", "1", "10", "11", "1.5"]),
            "steps" => out.extend(["1", "2", "100", "101", "2.5"]),
            "seed" => {
                out.extend(["9007199254740991", "-9007199254740991", "-9007199254740992", "1.5"])
            }
            "guidance_scale" | "cfg_scale" => out.extend(["-0.5", "0", "100", "100.5", "1.5"]),
            "strength" | "denoising_strength" => {
                out.extend(["0.009", "0.01", "1", "1.5", "0.75"]);
            }
            "width" | "height" => {
                out.extend(["0", "1", "32", "65536", "65537", "95.5", "4096", "100"]);
            }
            _ => {}
        }
        out
    }

    /// Replaces `key`'s value, or appends the member.
    fn set(m: &mut Members, key: &[u8], value: &[u8]) {
        let mut found = false;
        for (name, text) in m.iter_mut() {
            if name == key {
                *text = value.to_vec();
                found = true;
            }
        }
        if !found {
            m.push((key.to_vec(), value.to_vec()));
        }
    }

    fn mutate(
        &mut self,
        m: &mut Members,
        setting: &Setting,
        endpoint: Endpoint,
        images: &Fixtures,
        truncate: &mut bool,
    ) {
        const SWAPS: [&str; 8] = ["1", "\"x\"", "true", "[]", "{}", "-1.5", "\"\"", "null"];
        const SIZES: [&str; 12] = [
            "\"auto\"",
            "\"+32x32\"",
            "\"-32x32\"",
            "\" 32x32\"",
            "\"32x\"",
            "\"x32\"",
            "\"32x32x32\"",
            "\"2147483648x32\"",
            "\"1024X1024\"",
            "\"0032x064\"",
            "\"4096x1152\"",
            "\"512x512\"",
        ];
        const OPENAI_LORAS: [&str; 12] = [
            "[]",
            "null",
            "{}",
            "[1]",
            r#"[{"name":"nope"}]"#,
            r#"[{"name":"ink","scale":10.5}]"#,
            r#"[{"name":"ink","scale":-10}]"#,
            r#"[{"name":"ink","weight":1}]"#,
            r#"[{"name":5}]"#,
            r#"[{"name":"ink"},{"name":"ink"}]"#,
            r#"[{"scale":1}]"#,
            r#"[{"name":"clay","scale":"1"}]"#,
        ];
        const SDAPI_LORAS: [&str; 15] = [
            "[]",
            "{}",
            "\"x\"",
            r#"[{"path":"nope.safetensors"}]"#,
            r#"[{"path":"style.safetensors"}]"#,
            r#"[{"path":""}]"#,
            r#"[{"path":null}]"#,
            r#"[{"path":1}]"#,
            r#"[{"path":"clay.safetensors","multiplier":6},{"path":"clay.safetensors","multiplier":6}]"#,
            r#"[{"path":"clay.safetensors","multiplier":"x","is_high_noise":true}]"#,
            r#"[{"path":"nope","is_high_noise":true}]"#,
            r#"[{"path":"clay.safetensors","is_high_noise":1}]"#,
            r#"[{"path":"ink/style.safetensors","multiplier":1e308},{"path":"ink/style.safetensors","multiplier":1e308}]"#,
            r#"[{"path":"clay","multiplier":2,"is_high_noise":null}]"#,
            r#"[{"path":"clay.safetensors"}]"#,
        ];
        let openai = matches!(endpoint, Endpoint::Generations | Endpoint::Edits);
        match self.random.below(9) {
            0 => {
                if !m.is_empty() {
                    let at = self.random.below(m.len());
                    m.remove(at);
                }
            }
            1 => {
                if !m.is_empty() {
                    let at = self.random.below(m.len());
                    m[at].1 = b"null".to_vec();
                }
            }
            2 => {
                if !m.is_empty() {
                    let at = self.random.below(m.len());
                    m[at].1 = self.pick(&SWAPS).as_bytes().to_vec();
                }
            }
            3 => {
                const OPENAI_KEYS: [&str; 5] = ["n", "seed", "steps", "guidance_scale", "strength"];
                const SDAPI_KEYS: [&str; 7] = [
                    "batch_size",
                    "seed",
                    "steps",
                    "cfg_scale",
                    "width",
                    "height",
                    "denoising_strength",
                ];
                let key = *self.pick(if openai { &OPENAI_KEYS[..] } else { &SDAPI_KEYS[..] });
                let value = *self.pick(&Self::bounds(key));
                Self::set(m, key.as_bytes(), value.as_bytes());
            }
            4 => {
                if openai {
                    let size = *self.pick(&SIZES);
                    m.push(member("size", size));
                } else {
                    let name = if self.chance(50) { "width" } else { "height" };
                    let value = *self.pick(&Self::bounds("width"));
                    m.push(member(name, value));
                }
            }
            5 => {
                let (key, values) =
                    if openai { ("loras", &OPENAI_LORAS[..]) } else { ("lora", &SDAPI_LORAS[..]) };
                let value = *self.pick(values);
                m.push(member(key, value));
            }
            6 => {
                if !m.is_empty() {
                    let mut copy = m[self.random.below(m.len())].clone();
                    copy.1 = self.pick(&SWAPS).as_bytes().to_vec();
                    m.push(copy);
                }
            }
            7 => *truncate = true,
            _ => {
                // Another valid value, so mutated bodies are often still
                // accepted.
                let fresh = self.valid(setting, endpoint, images);
                let (key, value) = &fresh[self.random.below(fresh.len())];
                Self::set(m, key, value);
            }
        }
    }
}

fn grid(
    harness: &Harness<'_>,
    generator: &mut Generator,
    endpoint: Endpoint,
    images: &Fixtures,
    totals: &mut Totals,
) {
    // 80 bodies per JSON endpoint, 60 per image endpoint; 5 variants each.
    let bodies = if matches!(endpoint, Endpoint::Edits | Endpoint::Img2img) { 60 } else { 80 };
    for body in 0..bodies {
        let valid = generator.valid(harness.setting, endpoint, images);
        for variant in 0..5 {
            let mut members = valid.clone();
            let mut truncate = false;
            if variant > 0 {
                generator.mutate(&mut members, harness.setting, endpoint, images, &mut truncate);
            }
            let mut text = if endpoint == Endpoint::Edits {
                let mut parts = Members::new();
                let uploads = 1 + generator.random.below(3);
                for _ in 0..uploads {
                    let name = if generator.chance(50) { "image" } else { "image[]" };
                    let image = generator.pick(&images.valid).clone();
                    parts.push((name.as_bytes().to_vec(), image));
                }
                for (name, value) in &members {
                    let value = if json_field(name) { value.clone() } else { unquote(value) };
                    parts.push((name.clone(), value));
                }
                // Form text is bytes; the prompt must reach the runner as
                // the replaced handler read it.
                for (name, value) in &mut parts {
                    if (name == b"prompt" || name == b"user") && generator.chance(30) {
                        *value = b"\xff\xfe caf\xe9".to_vec();
                    }
                }
                generator.shuffle(&mut parts);
                form(&parts)
            } else {
                json(&members)
            };
            if truncate {
                let size = generator.random.below(text.len() + 1);
                text.truncate(size);
            }
            let request = if endpoint == Endpoint::Edits {
                post(endpoint, text, &form_type())
            } else {
                post_json(endpoint, text)
            };
            harness.check(totals, endpoint, request, &format!("grid {body}.{variant}"));
        }
    }
}

fn edges(harness: &Harness<'_>, images: &Fixtures, totals: &mut Totals) {
    let json_case = |totals: &mut Totals, endpoint: Endpoint, body: &[u8], label: &str| {
        harness.check(totals, endpoint, post_json(endpoint, body), label);
    };
    let form_case = |totals: &mut Totals, parts: &Members, label: &str, content_type: &str| {
        harness.check(
            totals,
            Endpoint::Edits,
            post(Endpoint::Edits, form(parts), content_type),
            label,
        );
    };
    let png = &images.valid[0];
    let typed = form_type();
    // Methods and content types stay in the handlers.
    for endpoint in ENDPOINTS {
        let mut get = post_json(endpoint, &br#"{"prompt":"a"}"#[..]);
        get.method = "GET".into();
        harness.check(totals, endpoint, get, "GET");
        json_case(totals, endpoint, b"", "empty");
        json_case(totals, endpoint, b"{", "invalid");
        json_case(totals, endpoint, b"[1]", "array");
        json_case(totals, endpoint, b"{\"prompt\":\"\xff\"}", "non-UTF-8 JSON");
        json_case(totals, endpoint, br#"{"prompt":"oom"}"#, "oom");
        json_case(totals, endpoint, br#"{"prompt":"fail"}"#, "fail");
    }
    harness.check(
        totals,
        Endpoint::Generations,
        post(Endpoint::Generations, br#"{"prompt":"a"}"#.to_vec(), "text/plain"),
        "content type",
    );
    // Inline images.
    for image in &images.inline_valid {
        let body = format!(r#"{{"prompt":"a","image":{image}}}"#);
        json_case(totals, Endpoint::Generations, body.as_bytes(), "inline");
    }
    for image in &images.inline_invalid {
        let body = format!(r#"{{"prompt":"a","image":{image}}}"#);
        json_case(totals, Endpoint::Generations, body.as_bytes(), "bad inline");
        let body = format!(r#"{{"prompt":"a","init_images":[{image}]}}"#);
        json_case(totals, Endpoint::Img2img, body.as_bytes(), "bad init");
    }
    for member in ["null", "[]", "{}", "\"x\"", "[1,2]"] {
        let body = format!(r#"{{"prompt":"a","init_images":{member}}}"#);
        json_case(totals, Endpoint::Img2img, body.as_bytes(), "init_images");
    }
    // The frozen handlers refused masks; sdapi.rs and the Qwen-Image model
    // tests cover inpainting. A null mask stays absent on both.
    let body = format!(
        r#"{{"prompt":"a","mask":null,"denoising_strength":0.5,"init_images":[{}]}}"#,
        images.inline_valid[4]
    );
    json_case(totals, Endpoint::Img2img, body.as_bytes(), "mask null");
    // Canvases: one given side keeps the init image's aspect ratio.
    for image in &images.inline_valid {
        for sides in ["", r#""width":512,"#, r#""height":512,"#, r#""width":4096,"height":64,"#] {
            let body = format!(r#"{{"prompt":"a",{sides}"init_images":[{image}]}}"#);
            json_case(totals, Endpoint::Img2img, body.as_bytes(), "canvas");
        }
    }
    for image in &images.inline_valid {
        let body = format!(r#"{{"prompt":"a","strength":0.5,"image":{image}}}"#);
        json_case(totals, Endpoint::Generations, body.as_bytes(), "auto canvas");
    }
    // Multipart.
    let with_png = |rest: &[(&[u8], &[u8])]| {
        let mut parts: Members = vec![(b"image".to_vec(), png.clone())];
        parts.extend(rest.iter().map(|(name, value)| (name.to_vec(), value.to_vec())));
        parts
    };
    form_case(totals, &with_png(&[(b"prompt", b"a")]), "base", &typed);
    form_case(
        totals,
        &with_png(&[(b"prompt", b"\xff\xfe"), (b"negative_prompt", b"caf\xe9")]),
        "non-UTF-8 prompts",
        &typed,
    );
    form_case(
        totals,
        &with_png(&[(b"prompt", b"caf\xe9"), (b"quality", b"high")]),
        "non-UTF-8 prompt",
        &typed,
    );
    form_case(totals, &with_png(&[(b"prompt", b"a"), (b"model", b"\xff")]), "model", &typed);
    form_case(totals, &with_png(&[(b"prompt", b"a"), (b"size", b"32\xffx32")]), "size", &typed);
    form_case(
        totals,
        &with_png(&[(b"prompt", b"a"), (b"background", b"\xff")]),
        "background",
        &typed,
    );
    form_case(totals, &with_png(&[(b"prompt", b"a"), (b"n", b"\xff")]), "n", &typed);
    form_case(
        totals,
        &with_png(&[(b"prompt", b"a"), (b"\xff", b"1"), (b"\xff", b"2")]),
        "dup",
        &typed,
    );
    form_case(totals, &with_png(&[(b"prompt", b"a"), (b"pr\xffompt", b"1")]), "ignored", &typed);
    form_case(totals, &with_png(&[(b"prompt", b"a"), (b"prompt", b"b")]), "dup prompt", &typed);
    form_case(totals, &vec![member("prompt", "a")], "no image", &typed);
    let invalid = &images.invalid[0];
    form_case(
        totals,
        &vec![(b"image".to_vec(), invalid.clone()), member("prompt", "a"), member("prompt", "a")],
        "invalid before dup",
        &typed,
    );
    form_case(
        totals,
        &vec![member("prompt", "a"), member("prompt", "a"), (b"image".to_vec(), invalid.clone())],
        "dup before invalid",
        &typed,
    );
    for image in &images.invalid {
        form_case(
            totals,
            &vec![(b"image".to_vec(), image.clone()), member("prompt", "a")],
            "invalid image",
            &typed,
        );
    }
    for image in &images.valid {
        for strength in ["0.5", "1"] {
            let parts = vec![
                (b"image[]".to_vec(), image.clone()),
                (b"image".to_vec(), images.valid[2].clone()),
                member("prompt", "a"),
                member("strength", strength),
            ];
            form_case(totals, &parts, "uploads", &typed);
        }
    }
    let mut ten = vec![member("prompt", "a")];
    for _ in 0..10 {
        ten.push((b"image".to_vec(), images.valid[1].clone()));
    }
    form_case(totals, &ten, "10 images", &typed);
    ten.push((b"image".to_vec(), images.valid[1].clone()));
    form_case(totals, &ten, "11 images", &typed);
    let over = large_form(&Members::new(), (20 << 20) + 1);
    let together = large_form(&vec![(b"image".to_vec(), png.clone())], (20 << 20) - png.len() + 1);
    harness.check(totals, Endpoint::Edits, post(Endpoint::Edits, over, &typed), "20 MiB + 1");
    harness.check(
        totals,
        Endpoint::Edits,
        post(Endpoint::Edits, together, &typed),
        "20 MiB together",
    );
    let prompt = vec![b'p'; 65536];
    form_case(totals, &with_png(&[(b"prompt", &prompt)]), "64 KiB", &typed);
    let prompt = vec![b'p'; 65537];
    form_case(totals, &with_png(&[(b"prompt", &prompt)]), "64 KiB + 1", &typed);
    let mut fields = with_png(&[(b"prompt", b"a")]);
    let mut i = 0;
    while fields.len() < 32 {
        fields.push(member(&format!("f{i}"), "x"));
        i += 1;
    }
    form_case(totals, &fields, "32 fields", &typed);
    fields.push(member("g", "x"));
    form_case(totals, &fields, "33 fields", &typed);
    let base = with_png(&[(b"prompt", b"a")]);
    form_case(totals, &base, "not a form", "text/plain");
    form_case(totals, &base, "bad boundary", "multipart/form-data; boundary=");
    let headers = format!("--{BOUNDARY}\r\n").into_bytes();
    harness.check(totals, Endpoint::Edits, post(Endpoint::Edits, headers, &typed), "headers");
    let unclosed =
        format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\na")
            .into_bytes();
    harness.check(
        totals,
        Endpoint::Edits,
        post(Endpoint::Edits, unclosed, &typed),
        "no closing boundary",
    );
}

#[test]
fn image_handlers_match_their_reference() {
    logging::set_level(LogLevel::Error);
    let images = fixtures();
    let start = Instant::now();
    let mut totals = Totals::default();
    for (index, setting) in SETTINGS.iter().enumerate() {
        let side = || {
            let recorder = Recorder::default();
            Side { service: service(setting, &recorder), recorder }
        };
        let harness = Harness { setting, index, reference: side(), production: side() };
        let mut generator = Generator { random: Random::new(1506) };
        for endpoint in ENDPOINTS {
            grid(&harness, &mut generator, endpoint, &images, &mut totals);
        }
        edges(&harness, &images, &mut totals);
    }
    let mut all = 0;
    for (index, setting) in SETTINGS.iter().enumerate() {
        let mut line = format!("{:<6}", setting.name);
        for (e, name) in ENDPOINT_NAMES.iter().enumerate() {
            all += totals.cases[index][e];
            line.push_str(&format!(
                "  {name} {}/{}",
                totals.accepted[index][e], totals.cases[index][e]
            ));
        }
        println!("{line}");
    }
    println!(
        "image_request: {all} cases, {} differences, {:.3} s (reference {:.3} s, Rust {:.3} s)",
        totals.differences,
        start.elapsed().as_secs_f64(),
        totals.seconds[0],
        totals.seconds[1]
    );
    assert_eq!(totals.differences, 0);
}
