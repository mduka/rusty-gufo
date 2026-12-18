//! Port of `tests/cli/sdapi_test.cpp` (Gufo #1214): the A1111 (sdapi)
//! image API in stable-diffusion.cpp's dialect, and its separation from the
//! OpenAI image API. A recording runner and a fake codec stand in for the
//! model; the server cases check the routing of an image server against
//! a text server's stubs.

mod common;
mod http_fixture;
mod image_fixture;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use gufo_core::json::{self, Value};
use gufo_core::text::Error;
use gufo_ext_image::{
    Image, ImageCapabilities, ImageError, ImageLora, ImageMetrics, ImageRequest, ImageResult,
};
use gufo_serve::http::server::{HttpServer, HttpServices};
use gufo_serve::http::{HttpResponse, HttpServerOptions};
use gufo_serve::image_api::{
    ImageLoraOptions, ImageService, ImageServiceOptions, handle_image_api_request,
};
use gufo_serve::sdapi::{handle_sdapi_request, is_sdapi_path};
use http_fixture::{RunningServer, body_of, expect_status};
use image_fixture::{FakeCodec, encoded, json_request, model, sized};

#[derive(Default)]
struct Recorder {
    seen: Vec<ImageRequest>,
    exhausted: bool,
    /// Leave the applied guidance scale unreported; the Qwen-Image runner
    /// reports it.
    silent_guidance: bool,
}

const ALL: ImageCapabilities =
    ImageCapabilities { guidance: true, image_to_image: true, inpainting: true };

fn make_service(
    recorder: &Arc<Mutex<Recorder>>,
    capabilities: ImageCapabilities,
    loras: ImageLoraOptions,
) -> ImageService {
    tuned_service(recorder, capabilities, loras, 0)
}

/// [`make_service`] with `--steps-default`.
fn tuned_service(
    recorder: &Arc<Mutex<Recorder>>,
    capabilities: ImageCapabilities,
    loras: ImageLoraOptions,
    steps_default: i32,
) -> ImageService {
    let recorder = Arc::clone(recorder);
    model(move |request, _| {
        let mut recorder = recorder.lock().expect("recorder");
        if recorder.exhausted {
            return Err(ImageError::Resource("does not fit now".into()));
        }
        recorder.seen.push(request.clone());
        Ok(ImageResult {
            image: Image { width: 2, height: 1, rgba: vec![1, 2, 3, 255, 4, 5, 6, 255] },
            metrics: ImageMetrics {
                steps: if request.steps != 0 { request.steps } else { 40 },
                guidance_scale: (!recorder.silent_guidance)
                    .then(|| request.guidance_scale.unwrap_or(1.0)),
                ..ImageMetrics::default()
            },
        })
    })
    .with_capabilities(capabilities)
    .serve(ImageServiceOptions {
        model_id: "Qwen-Image-2.1".into(),
        model_aliases: vec!["qwen-image".into()],
        loras,
        steps_default,
    })
    .expect("service")
}

/// Black on the left, white from column `white` (`width / 2` when `None`).
fn mask_base64(width: i32, height: i32, white: Option<i32>) -> String {
    let white = white.unwrap_or(width / 2);
    let mut image = Image { width, height, rgba: vec![255; width as usize * height as usize * 4] };
    for y in 0..height {
        for x in 0..white {
            let pixel = (y * width + x) as usize * 4;
            image.rgba[pixel..pixel + 3].fill(0);
        }
    }
    encoded(&image)
}

fn post(service: &ImageService, route: &str, body: &str) -> HttpResponse {
    handle_sdapi_request(&json_request("POST", &format!("/sdapi/v1/{route}"), body), service)
}

fn get(service: &ImageService, route: &str) -> HttpResponse {
    handle_sdapi_request(&json_request("GET", &format!("/sdapi/v1/{route}"), ""), service)
}

fn body(response: &HttpResponse) -> Value {
    json::parse(&response.body).expect("JSON")
}

fn text(response: &HttpResponse) -> String {
    String::from_utf8_lossy(&response.body).into_owned()
}

fn require_error(response: &HttpResponse, status: u16, message: &str) {
    assert_eq!(response.status, status, "{}", text(response));
    let body = body(response);
    assert!(
        body.is_object() && body.len() == 1 && body.member_str("error", "").contains(message),
        "{}",
        text(response)
    );
}

fn last(recorder: &Arc<Mutex<Recorder>>) -> ImageRequest {
    recorder.lock().expect("recorder").seen.last().cloned().expect("a generation")
}

fn seen(recorder: &Arc<Mutex<Recorder>>) -> usize {
    recorder.lock().expect("recorder").seen.len()
}

#[test]
fn txt2img() {
    let recorder: Arc<Mutex<Recorder>> = Arc::default();
    let service = make_service(&recorder, ALL, ImageLoraOptions::default());
    // Model defaults, not A1111's processing defaults.
    let response = post(&service, "txt2img", r#"{"prompt":"a red cube"}"#);
    assert_eq!(response.status, 200, "{}", text(&response));
    let request = last(&recorder);
    assert!(
        request.prompt == "a red cube"
            && request.negative_prompt.is_empty()
            && request.guidance_scale.is_none()
            && request.steps == 0
            && request.width == 1024
            && request.height == 1024
            && request.strength == 1.0
            && request.init_image.is_none()
            && request.loras.is_empty(),
        "txt2img defaults"
    );
    let reply = body(&response);
    assert_eq!(reply.find("images").expect("images").len(), 1);
    assert_eq!(
        reply.find("parameters").expect("parameters").member_str("prompt", ""),
        "a red cube"
    );
    let png = gufo_base64::decode_to_vec(
        reply.find("images").expect("images").items()[0].str().as_bytes(),
        true,
        usize::MAX,
    )
    .expect("plain base64");
    assert_eq!(FakeCodec.decode(&png).expect("image").width, 2);
    let info_text = reply.find("info").expect("info");
    assert!(info_text.is_string(), "info is a JSON string");
    let info = json::parse_str(info_text.str()).expect("info JSON");
    // An omitted cfg_scale reports the scale the runner applied.
    assert!(
        info.member_double("cfg_scale", 0.0) == 1.0
            && info.member_double("steps", 0.0) == 40.0
            && info.member_str("sampler_name", "") == "Euler"
            && !info.contains("denoising_strength")
            && info.find("all_seeds").expect("seeds").len() == 1
            && info.find("infotexts").expect("infotexts").len() == 1,
        "{}",
        info_text.str()
    );
    assert_eq!(
        info.find("infotexts").expect("infotexts").items()[0].str(),
        "a red cube\nSteps: 40, Sampler: Euler, CFG scale: 1, Seed: ".to_owned()
            + &request.seed.to_string()
            + ", Size: 1024x1024, Model: Qwen-Image-2.1, Version: gufo"
    );

    // Client values, A1111 extras ignored, seeds advancing per batch image.
    let response = post(
        &service,
        "txt2img",
        r#"{
    "prompt":"a <lora:style:1> cube","negative_prompt":"blur","cfg_scale":7,
    "steps":20,"seed":42,"width":512,"height":768,"batch_size":3,"n_iter":4,
    "sampler_name":"DPM++ 2M","scheduler":"karras","clip_skip":2,
    "denoising_strength":0.7,"init_images":["x"],"enable_hr":false,
    "restore_faces":false,"override_settings":{},"guidance_scale":2,
    "loras":[{"name":"x"}],"size":"256x256","n":2,"seed_resize_from_h":-1,
    "alwayson_scripts":{}}"#,
    );
    assert_eq!(response.status, 200, "{}", text(&response));
    assert_eq!(seen(&recorder), 4, "batch_size images, n_iter ignored");
    for i in 0..3 {
        let image = recorder.lock().expect("recorder").seen[1 + i].clone();
        assert!(
            image.prompt == "a <lora:style:1> cube"
                && image.negative_prompt == "blur"
                && image.guidance_scale == Some(7.0)
                && image.steps == 20
                && image.seed == 42 + i as u64
                && image.width == 512
                && image.height == 768
                && image.strength == 1.0
                && image.init_image.is_none()
                && image.loras.is_empty(),
            "txt2img values"
        );
    }
    let reply = body(&response);
    let info_text = reply.member_str("info", "");
    let info = json::parse_str(&info_text).expect("info JSON");
    assert!(
        reply.find("images").expect("images").len() == 3
            && info.member_double("seed", 0.0) == 42.0
            && info.member_double("cfg_scale", 0.0) == 7.0
            && info.find("all_seeds").expect("seeds").items()[2].as_double(0.0) == 44.0
            && info.find("infotexts").expect("infotexts").items()[0].str().contains(
                "Negative prompt: blur\nSteps: 20, Sampler: Euler, CFG scale: 7, Seed: 42, \
                     Size: 512x768"
            ),
        "{info_text}"
    );
    assert_eq!(
        reply.find("parameters").expect("parameters").member_str("sampler_name", ""),
        "DPM++ 2M",
        "parameters echo the request"
    );
    // The C++ byte layout of `info`.
    assert_eq!(
        info_text,
        "{\"prompt\":\"a <lora:style:1> cube\",\"negative_prompt\":\"blur\",\"seed\":42,\
         \"cfg_scale\":7,\"width\":512,\"height\":768,\"steps\":20,\"sampler_name\":\"Euler\",\
         \"version\":\"gufo\",\"infotexts\":[\
         \"a <lora:style:1> cube\\nNegative prompt: blur\\nSteps: 20, Sampler: Euler, CFG scale: \
         7, Seed: 42, Size: 512x768, Model: Qwen-Image-2.1, Version: gufo\",\
         \"a <lora:style:1> cube\\nNegative prompt: blur\\nSteps: 20, Sampler: Euler, CFG scale: \
         7, Seed: 43, Size: 512x768, Model: Qwen-Image-2.1, Version: gufo\",\
         \"a <lora:style:1> cube\\nNegative prompt: blur\\nSteps: 20, Sampler: Euler, CFG scale: \
         7, Seed: 44, Size: 512x768, Model: Qwen-Image-2.1, Version: gufo\"],\
         \"all_prompts\":[\"a <lora:style:1> cube\",\"a <lora:style:1> cube\",\
         \"a <lora:style:1> cube\"],\"all_negative_prompts\":[\"blur\",\"blur\",\"blur\"],\
         \"all_seeds\":[42,43,44],\"generation_info\":[\
         {\"seed\":42,\"steps_run\":20,\"loras\":[],\"total_ms\":0},\
         {\"seed\":43,\"steps_run\":20,\"loras\":[],\"total_ms\":0},\
         {\"seed\":44,\"steps_run\":20,\"loras\":[],\"total_ms\":0}]}"
    );

    // A runner that does not report its scale leaves an omitted one null.
    recorder.lock().expect("recorder").silent_guidance = true;
    let response = post(&service, "txt2img", r#"{"prompt":"p"}"#);
    assert_eq!(response.status, 200);
    let info = json::parse_str(&body(&response).member_str("info", "")).expect("info");
    assert!(info.find("cfg_scale").expect("cfg_scale").is_null());
    assert!(!info.find("infotexts").expect("infotexts").items()[0].str().contains("CFG scale"));
    recorder.lock().expect("recorder").silent_guidance = false;

    // Null means default; any negative seed is random.
    let response =
        post(&service, "txt2img", r#"{"prompt":"p","seed":-7,"steps":null,"cfg_scale":null}"#);
    let request = last(&recorder);
    assert!(
        response.status == 200 && request.steps == 0 && request.guidance_scale.is_none(),
        "{}",
        text(&response)
    );
    assert!(request.seed < 1 << 53);

    let count = seen(&recorder);
    require_error(&post(&service, "txt2img", ""), 400, "empty body");
    require_error(&post(&service, "txt2img", "{"), 400, "invalid JSON");
    require_error(&post(&service, "txt2img", "[]"), 400, "JSON object");
    require_error(&post(&service, "txt2img", r#"{"prompt":""}"#), 400, "prompt required");
    require_error(&post(&service, "txt2img", r#"{"negative_prompt":"x"}"#), 400, "prompt required");
    require_error(
        &post(&service, "txt2img", r#"{"prompt":"p","width":0}"#),
        400,
        "width and height must be positive",
    );
    require_error(
        &post(&service, "txt2img", r#"{"prompt":"p","width":500}"#),
        400,
        "multiples of 32",
    );
    require_error(
        &post(&service, "txt2img", r#"{"prompt":"p","width":2432,"height":1952}"#),
        400,
        "4.5 megapixels",
    );
    require_error(&post(&service, "txt2img", r#"{"prompt":"p","steps":1}"#), 400, "steps");
    require_error(
        &post(&service, "txt2img", r#"{"prompt":"p","steps":"20"}"#),
        400,
        "steps must be a number",
    );
    require_error(
        &post(&service, "txt2img", r#"{"prompt":"p","batch_size":11}"#),
        400,
        "batch_size must be an integer from 1 to 10",
    );
    require_error(
        &post(&service, "txt2img", r#"{"prompt":"p","cfg_scale":101}"#),
        400,
        "cfg_scale must be from 0 to 100",
    );
    require_error(
        &post(&service, "txt2img", r#"{"prompt":"p","seed":1.5}"#),
        400,
        "seed must be an integer from -9007199254740991 to 9007199254740991",
    );
    assert_eq!(seen(&recorder), count, "no inference for rejections");

    recorder.lock().expect("recorder").exhausted = true;
    let refused = post(&service, "txt2img", r#"{"prompt":"p"}"#);
    require_error(&refused, 503, "does not fit now");
    assert_eq!(refused.reason, "Service Unavailable");

    // A model without guidance refuses a negative prompt in sdapi's shape.
    let narrow_recorder: Arc<Mutex<Recorder>> = Arc::default();
    let narrow = service_without(&narrow_recorder);
    require_error(
        &post(&narrow, "txt2img", r#"{"prompt":"p","cfg_scale":7}"#),
        400,
        "does not support negative_prompt or guidance_scale",
    );
    assert_eq!(
        post(&narrow, "txt2img", r#"{"prompt":"p","cfg_scale":1}"#).status,
        200,
        "unguided scale accepted"
    );
}

fn service_without(recorder: &Arc<Mutex<Recorder>>) -> ImageService {
    make_service(recorder, ImageCapabilities::default(), ImageLoraOptions::default())
}

#[test]
fn img2img() {
    let recorder: Arc<Mutex<Recorder>> = Arc::default();
    let service = make_service(&recorder, ALL, ImageLoraOptions::default());
    let init = encoded(&sized(100, 60));
    let response = post(
        &service,
        "img2img",
        &format!(r#"{{"prompt":"p","init_images":["{init}","ignored"],"denoising_strength":0.5}}"#),
    );
    assert_eq!(response.status, 200, "{}", text(&response));
    let request = last(&recorder);
    assert!(
        request.init_image.as_ref().is_some_and(|i| i.width == 100)
            && request.width == 96
            && request.height == 64
            && request.strength == 0.5
            && request.images.is_empty(),
        "first init image on the 32-pixel grid"
    );
    let info = json::parse_str(&body(&response).member_str("info", "")).expect("info");
    assert!(
        info.member_double("denoising_strength", 0.0) == 0.5
            && info.find("steps").expect("steps").is_null(),
        "img2img info"
    );
    // --steps-default is forwarded and reported below full strength.
    let tuned_recorder: Arc<Mutex<Recorder>> = Arc::default();
    let tuned = tuned_service(&tuned_recorder, ALL, ImageLoraOptions::default(), 20);
    let tuned_response = post(
        &tuned,
        "img2img",
        &format!(r#"{{"prompt":"p","init_images":["{init}"],"denoising_strength":0.5}}"#),
    );
    assert!(
        tuned_response.status == 200 && last(&tuned_recorder).steps == 20,
        "{}",
        text(&tuned_response)
    );
    let tuned_info = json::parse_str(&body(&tuned_response).member_str("info", "")).expect("info");
    assert_eq!(tuned_info.member_double("steps", 0.0), 20.0, "default steps in info");
    assert!(
        info.find("infotexts").expect("infotexts").items()[0]
            .str()
            .ends_with(", Model: Qwen-Image-2.1, Denoising strength: 0.5, Version: gufo")
    );

    // Omitted or negative strength is sd.cpp's and A1111's 0.75; values
    // clamp into range.
    for (field, strength) in [
        ("", 0.75),
        (r#","denoising_strength":-1"#, 0.75),
        (r#","denoising_strength":1.5"#, 1.0),
        (r#","denoising_strength":0"#, 0.01),
    ] {
        let response = post(
            &service,
            "img2img",
            &format!(r#"{{"prompt":"p","init_images":["data:image/png;base64,{init}"]{field}}}"#),
        );
        assert!(
            response.status == 200 && last(&recorder).strength == strength,
            "{field} {}",
            text(&response)
        );
    }
    // One given side keeps the aspect ratio; both given are used as sent.
    let response = post(
        &service,
        "img2img",
        &format!(r#"{{"prompt":"p","width":320,"init_images":["{init}"]}}"#),
    );
    let request = last(&recorder);
    assert!(
        response.status == 200 && request.width == 320 && request.height == 192,
        "aspect from init image"
    );
    let response = post(
        &service,
        "img2img",
        &format!(r#"{{"prompt":"p","width":256,"height":512,"init_images":["{init}"]}}"#),
    );
    let request = last(&recorder);
    assert!(
        response.status == 200 && request.width == 256 && request.height == 512,
        "explicit size"
    );
    // Qwen-Image-2.1's largest recommended size fits the limits (#1324).
    let response = post(&service, "txt2img", r#"{"prompt":"p","width":2400,"height":1792}"#);
    let request = last(&recorder);
    assert!(
        response.status == 200 && request.width == 2400 && request.height == 1792,
        "recommended size {}",
        text(&response)
    );
    // A canvas over the size limits scales down to fit.
    let response = post(
        &service,
        "img2img",
        &format!(r#"{{"prompt":"p","init_images":["{}"]}}"#, encoded(&sized(4200, 40))),
    );
    let request = last(&recorder);
    assert!(
        response.status == 200 && request.width == 4096 && request.height == 32,
        "oversized canvas fitted"
    );
    // The size checks refuse a side derived from an extreme aspect ratio.
    require_error(
        &post(
            &service,
            "img2img",
            &format!(
                r#"{{"prompt":"p","width":4096,"init_images":["{}"]}}"#,
                encoded(&sized(1, 40000))
            ),
        ),
        400,
        "image size must be multiples of 32, at most 4096 per side and 4.5 megapixels",
    );

    require_error(&post(&service, "img2img", r#"{"prompt":"p"}"#), 400, "init_images required");
    require_error(
        &post(&service, "img2img", r#"{"prompt":"p","init_images":[]}"#),
        400,
        "init_images required",
    );
    require_error(
        &post(&service, "img2img", r#"{"prompt":"p","init_images":["https://example.com/a.png"]}"#),
        400,
        "init_images entries must be base64 images or data URLs",
    );
    // Inpainting: white repaints, as in A1111 and sd.cpp, unless inverted.
    require_error(
        &post(
            &service,
            "img2img",
            &format!(r#"{{"prompt":"p","mask":"x","init_images":["{init}"]}}"#),
        ),
        400,
        "mask must be a base64 image",
    );
    let mask = mask_base64(100, 60, None);
    for invert in [0, 1] {
        let response = post(
            &service,
            "img2img",
            &format!(
                r#"{{"prompt":"p","init_images":["{init}"],"mask":"data:image/png;base64,{mask}","inpainting_mask_invert":{invert}}}"#
            ),
        );
        assert_eq!(response.status, 200, "{}", text(&response));
        let masked = last(&recorder);
        let mask = masked.mask.as_ref().expect("img2img mask");
        assert!(
            mask.width == 100
                && mask.height == 60
                && masked.strength == 0.75
                && mask.values[0] == if invert == 1 { 255 } else { 0 }
                && mask.values[99] == if invert == 1 { 0 } else { 255 },
            "img2img mask"
        );
    }
    require_error(
        &post(
            &service,
            "img2img",
            &format!(
                r#"{{"prompt":"p","init_images":["{init}"],"mask":"{}"}}"#,
                mask_base64(50, 30, None)
            ),
        ),
        400,
        "start image's size",
    );
    require_error(
        &post(
            &service,
            "img2img",
            &format!(
                r#"{{"prompt":"p","init_images":["{init}"],"mask":"{}"}}"#,
                mask_base64(100, 60, Some(100))
            ),
        ),
        400,
        "no pixels to repaint",
    );
    // Inverted, an all-white mask repaints nothing either.
    require_error(
        &post(
            &service,
            "img2img",
            &format!(
                r#"{{"prompt":"p","init_images":["{init}"],"mask":"{}","inpainting_mask_invert":1}}"#,
                mask_base64(100, 60, Some(0))
            ),
        ),
        400,
        "black with inpainting_mask_invert",
    );

    let plain_recorder: Arc<Mutex<Recorder>> = Arc::default();
    let plain = make_service(
        &plain_recorder,
        ImageCapabilities { guidance: true, image_to_image: false, inpainting: false },
        ImageLoraOptions::default(),
    );
    require_error(
        &post(
            &plain,
            "img2img",
            &format!(r#"{{"prompt":"p","denoising_strength":0.5,"init_images":["{init}"]}}"#),
        ),
        400,
        "model Qwen-Image-2.1 does not support image to image (strength)",
    );
    require_error(
        &post(
            &plain,
            "img2img",
            &format!(
                r#"{{"prompt":"p","denoising_strength":1,"init_images":["{init}"],"mask":"{mask}"}}"#
            ),
        ),
        400,
        "does not support inpainting",
    );
}

fn lora(name: &str, scale: f32) -> ImageLora {
    ImageLora { name: name.into(), scale }
}

#[test]
fn loras() {
    let recorder: Arc<Mutex<Recorder>> = Arc::default();
    let service = make_service(
        &recorder,
        ImageCapabilities { guidance: true, image_to_image: false, inpainting: false },
        ImageLoraOptions {
            files: [
                ("style", "/x/one/lora.safetensors"),
                ("ink", "/x/two/lora.safetensors"),
                ("fix", "/x/fix.safetensors"),
            ]
            .into_iter()
            .map(|(name, path)| (name.to_owned(), PathBuf::from(path)))
            .collect(),
            defaults: vec![lora("fix", 0.5)],
        },
    );
    let listed = get(&service, "loras");
    assert_eq!(listed.status, 200, "{}", text(&listed));
    let list = body(&listed);
    assert!(
        list.len() == 3
            && list.items()[0].member_str("name", "") == "style"
            && list.items()[0].member_str("path", "") == "style/lora.safetensors"
            && list.items()[0].member_str("display_path", "") == "/x/one/lora.safetensors"
            && list.items()[2].member_str("path", "") == "fix.safetensors"
            && list.items()[2].member_double("default_scale", 0.0) == 0.5,
        "{}",
        text(&listed)
    );

    let loras = |field: &str| {
        let response = post(&service, "txt2img", &format!(r#"{{"prompt":"p"{field}}}"#));
        assert_eq!(response.status, 200, "{}", text(&response));
        last(&recorder).loras
    };
    assert_eq!(loras(""), [lora("fix", 0.5)], "omitted uses the defaults");
    assert_eq!(loras(r#","lora":null"#), [lora("fix", 0.5)], "null as omitted");
    assert_eq!(
        loras(r#","lora":{"path":"fix.safetensors"}"#),
        [lora("fix", 0.5)],
        "non-array ignored"
    );
    assert!(loras(r#","lora":[]"#).is_empty(), "empty list clears the defaults");
    assert_eq!(
        loras(
            r#","lora":[{"path":"style/lora.safetensors","multiplier":0.8},
                {"path":"fix.safetensors"}]"#
        ),
        [lora("style", 0.8), lora("fix", 1.0)],
        "two adapters"
    );
    assert_eq!(
        loras(
            r#","lora":[{"path":"fix.safetensors","multiplier":0.25},
                "skip",{"path":"ink/lora.safetensors","multiplier":-1},
                {"path":"fix.safetensors","multiplier":0.5}]"#
        ),
        [lora("fix", 0.75), lora("ink", -1.0)],
        "repeated paths sum, non-objects skipped"
    );
    assert!(
        loras(r#","lora":[{"path":"fix.safetensors","is_high_noise":true}]"#).is_empty(),
        "high-noise entries skipped on a single-stage model"
    );
    // Multipliers are reported as their shortest float text.
    let response = post(
        &service,
        "txt2img",
        r#"{"prompt":"p","lora":[{"path":"style/lora.safetensors","multiplier":0.8}]}"#,
    );
    assert!(
        body(&response)
            .member_str("info", "")
            .contains(r#""loras":[{"name":"style","multiplier":0.8}]"#),
        "{}",
        text(&response)
    );

    let count = seen(&recorder);
    require_error(
        &post(&service, "txt2img", r#"{"prompt":"p","lora":[{"path":"none.safetensors"}]}"#),
        400,
        "invalid lora path: none.safetensors",
    );
    require_error(
        &post(&service, "txt2img", r#"{"prompt":"p","lora":[{"path":"lora.safetensors"}]}"#),
        400,
        "invalid lora path",
    );
    require_error(
        &post(&service, "txt2img", r#"{"prompt":"p","lora":[{"multiplier":1}]}"#),
        400,
        "lora.path required",
    );
    require_error(
        &post(
            &service,
            "txt2img",
            r#"{"prompt":"p","lora":[{"path":"fix.safetensors",
                    "multiplier":6},{"path":"fix.safetensors","multiplier":6}]}"#,
        ),
        400,
        "lora multiplier must be finite and at most 10 in magnitude",
    );
    require_error(
        &post(
            &service,
            "txt2img",
            r#"{"prompt":"p","lora":[{"path":"fix.safetensors",
                    "is_high_noise":1}]}"#,
        ),
        400,
        "lora.is_high_noise must be a boolean",
    );
    assert_eq!(seen(&recorder), count, "no inference for rejections");

    // The OpenAI route keeps its own schema: `lora` there is unknown.
    let openai = json_request(
        "POST",
        "/v1/images/generations",
        r#"{"prompt":"p","size":"256x256","cfg_scale":7,
                        "lora":[],"batch_size":3,"denoising_strength":0.5}"#,
    );
    let response = handle_image_api_request(&openai, &service).expect("handler");
    let request = last(&recorder);
    assert!(
        response.status == 200
            && seen(&recorder) == count + 1
            && request.loras == [lora("fix", 0.5)]
            && request.guidance_scale.is_none()
            && request.strength == 1.0,
        "sdapi fields are not OpenAI fields"
    );
}

#[test]
fn discovery() {
    let recorder: Arc<Mutex<Recorder>> = Arc::default();
    let service = make_service(&recorder, ALL, ImageLoraOptions::default());
    let read = |route: &str| {
        let response = get(&service, route);
        assert_eq!(response.status, 200, "{route} {}", text(&response));
        body(&response)
    };
    let mut options = read("options");
    assert!(
        options.member_str("samples_format", "") == "png"
            && options.member_str("sd_model_checkpoint", "") == "Qwen-Image-2.1",
        "options"
    );
    let models = read("sd-models");
    assert!(
        models.len() == 1
            && models.items()[0].member_str("title", "") == "Qwen-Image-2.1"
            && models.items()[0].member_str("model_name", "") == "Qwen-Image-2.1"
            && models.items()[0].contains("sha256")
            && models.items()[0].find("config").expect("config").is_null(),
        "sd-models"
    );
    assert!(
        read("samplers").items()[0].member_str("name", "") == "Euler"
            && read("schedulers").len() == 1
            && read("upscalers").items()[0].member_str("name", "") == "None"
            && read("latent-upscale-modes").is_array(),
        "selection lists"
    );
    assert_eq!(
        text(&get(&service, "samplers")),
        r#"[{"name":"Euler","aliases":["euler","k_euler"],"options":{}}]"#
    );
    assert_eq!(
        text(&get(&service, "upscalers")),
        r#"[{"name":"None","model_name":null,"model_path":null,"model_url":null,"scale":4}]"#
    );
    let progress = read("progress");
    assert!(
        progress.member_double("progress", 1.0) == 0.0
            && progress.find("state").expect("state").member_double("job_count", 1.0) == 0.0
            && progress.find("current_image").expect("image").is_null(),
        "idle progress"
    );

    // Clients select the loaded checkpoint (by ID or alias) before
    // generating.
    for model in ["Qwen-Image-2.1", "qwen-image"] {
        options.set("sd_model_checkpoint", model);
        let response = post(&service, "options", &options.dump().expect("dump"));
        assert!(response.status == 200 && text(&response) == "null", "{model}");
    }
    require_error(
        &post(&service, "options", r#"{"sd_model_checkpoint":"sdxl"}"#),
        400,
        "sd_model_checkpoint must name the loaded model Qwen-Image-2.1",
    );
    assert_eq!(
        post(&service, "options", r#"{"CLIP_stop_at_last_layers":2}"#).status,
        200,
        "other options accepted"
    );

    let method = |method: &str, route: &str| {
        handle_sdapi_request(&json_request(method, &format!("/sdapi/v1/{route}"), ""), &service)
    };
    let refused = method("GET", "txt2img");
    require_error(&refused, 405, "/sdapi/v1/txt2img requires POST");
    assert_eq!(refused.reason, "Method Not Allowed");
    require_error(&method("POST", "sd-models"), 405, "/sdapi/v1/sd-models requires GET");
    require_error(&method("POST", "loras"), 405, "/sdapi/v1/loras requires GET");
    require_error(&method("PUT", "options"), 405, "/sdapi/v1/options requires GET or POST");
    require_error(&method("POST", "interrupt"), 404, "no sdapi route for /sdapi/v1/interrupt");
    assert!(is_sdapi_path("/sdapi/v1/txt2img") && !is_sdapi_path("/v1/images/generations"));
}

/// `/progress` counts the generations that wait for or hold the model.
#[test]
fn progress_counts_pending_generations() {
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let entered = Arc::new(AtomicBool::new(false));
    let (runner_gate, runner_entered) = (Arc::clone(&gate), Arc::clone(&entered));
    let service = Arc::new(
        model(move |_, _| {
            runner_entered.store(true, Ordering::SeqCst);
            let (open, signal) = &*runner_gate;
            let mut open = open.lock().expect("gate");
            while !*open {
                open = signal.wait(open).expect("gate");
            }
            Ok(ImageResult { image: image_fixture::image(), ..ImageResult::default() })
        })
        .service("Qwen-Image-2.1"),
    );
    let worker = {
        let service = Arc::clone(&service);
        std::thread::spawn(move || {
            handle_sdapi_request(
                &json_request("POST", "/sdapi/v1/txt2img", r#"{"prompt":"p"}"#),
                &service,
            )
        })
    };
    while !entered.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let progress = body(&get(&service, "progress"));
    assert_eq!(progress.find("state").expect("state").member_double("job_count", 0.0), 1.0);
    *gate.0.lock().expect("gate") = true;
    gate.1.notify_all();
    assert_eq!(worker.join().expect("worker").status, 200);
    assert_eq!(service.pending(), 0);
}

/// A running image-only server.
struct ImageServer {
    server: Arc<HttpServer>,
    worker: Option<JoinHandle<()>>,
}

impl ImageServer {
    fn new(service: ImageService, hook_calls: Arc<AtomicUsize>) -> Self {
        let server = Arc::new(
            HttpServer::new(
                "127.0.0.1",
                0,
                None,
                HttpServices { images: Some(Arc::new(service)), ..HttpServices::default() },
                HttpServerOptions::default(),
            )
            .expect("server"),
        );
        server.on_fatal_failure(move |_| {
            hook_calls.fetch_add(1, Ordering::SeqCst);
        });
        server.start().expect("start");
        let running = Arc::clone(&server);
        let worker = std::thread::spawn(move || running.run(false));
        Self { server, worker: Some(worker) }
    }

    fn send(&self, method: &str, path: &str, body: &str) -> String {
        use std::io::{Read, Write};
        let mut stream =
            std::net::TcpStream::connect(("127.0.0.1", self.server.port())).expect("connect");
        stream.set_read_timeout(Some(Duration::from_secs(3))).expect("timeout");
        let request = format!(
            "{method} {path} HTTP/1.1\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(request.as_bytes()).expect("send");
        let mut response = Vec::new();
        let _ = stream.read_to_end(&mut response);
        String::from_utf8_lossy(&response).into_owned()
    }
}

impl Drop for ImageServer {
    fn drop(&mut self) {
        self.server.stop();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// An image server answers every A1111 route; a text server keeps the 501
/// stubs of its route table. A lost image device fails health and runs the
/// shutdown hook once.
#[test]
fn image_servers_route_sdapi_and_report_a_lost_device() {
    let lost = Arc::new(AtomicBool::new(false));
    let (failing, probe) = (Arc::clone(&lost), Arc::clone(&lost));
    let service = model(move |_, _| {
        failing.store(true, Ordering::SeqCst);
        Err(Error::runtime("Qwen-Image HIP error: device lost").into())
    })
    .with_device_lost(move || probe.load(Ordering::SeqCst))
    .service("Qwen-Image-2.1");
    let hook_calls = Arc::new(AtomicUsize::new(0));
    let server = ImageServer::new(service, Arc::clone(&hook_calls));
    let samplers = server.send("GET", "/sdapi/v1/samplers", "");
    expect_status(&samplers, 200);
    assert!(body_of(&samplers).contains("k_euler"), "{samplers}");
    expect_status(&server.send("POST", "/sdapi/v1/loras", ""), 405);
    expect_status(&server.send("GET", "/sdapi/v1/interrupt", ""), 404);
    expect_status(&server.send("GET", "/health", ""), 200);
    let failed = server.send("POST", "/sdapi/v1/txt2img", r#"{"prompt":"p"}"#);
    expect_status(&failed, 500);
    assert!(lost.load(Ordering::SeqCst));
    let health = server.send("GET", "/health", "");
    expect_status(&health, 503);
    assert!(health.contains(r#""code":"device_lost""#), "{health}");
    expect_status(&server.send("GET", "/health", ""), 503);
    assert_eq!(hook_calls.load(Ordering::SeqCst), 1);

    let text = RunningServer::new(HttpServerOptions::default());
    for (method, path) in
        [("POST", "/sdapi/v1/txt2img"), ("POST", "/sdapi/v1/img2img"), ("GET", "/sdapi/v1/loras")]
    {
        let response =
            text.send(&format!("{method} {path} HTTP/1.1\r\nContent-Length: 0\r\n\r\n"), false);
        expect_status(&response, 501);
    }
}
