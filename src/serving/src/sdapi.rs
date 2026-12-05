//! The AUTOMATIC1111 Stable Diffusion WebUI API (`/sdapi/v1/*`) in the
//! dialect of stable-diffusion.cpp's server (`src/serving/api/sdapi.cpp`). It
//! has its own request schema, responses and `{"error": ...}` errors; it
//! shares only the [`ImageService`] with the OpenAI image API and never
//! translates fields between the two.

use std::fmt::Write as _;

use gufo_core::json::{Value, format_number};
use gufo_core::text::ErrorKind;
use gufo_ext_image::{ImageError, ImageLora, ImageMetrics, ImageRequest};
use gufo_image_request::Api;

use crate::http::{HttpRequest, HttpResponse};
use crate::image_service::{
    DecodedImageRequest, GeneratedImage, ImageService, decimal, decode_image_request,
    generate_images, shortest_f32, validate_image_request,
};
use crate::metrics::format_general;

/// Qwen-Image samples the flow-matching schedule with Euler steps;
/// requested samplers and schedulers have no equivalent and are ignored.
const SAMPLER: &str = "Euler";
const PREFIX: &str = "/sdapi/v1/";

fn reply(status: u16, body: &Value) -> HttpResponse {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    HttpResponse::new(status, reason, body.dump().unwrap_or_default())
        .with_header("Content-Type", "application/json")
}

/// stable-diffusion.cpp's error shape, not A1111's `detail` or the OpenAI
/// envelope.
fn error(status: u16, message: &str) -> HttpResponse {
    reply(status, &Value::object().with("error", message))
}

/// The field, or `None` when absent or null; A1111 clients send null for
/// "default".
fn field<'a>(body: &'a Value, name: &str) -> Option<&'a Value> {
    body.find(name).filter(|value| !value.is_null())
}

/// `Info`: stable-diffusion.cpp's `prepare_info_field`, an A1111 `info`
/// object. Values a request left to the model come from the runner's
/// metrics, or are null when it does not report them (`cfg_scale`; `steps`
/// below full strength).
fn info(request: &ImageRequest, img2img: bool, images: &[GeneratedImage], model: &str) -> String {
    let (seed, metrics) =
        images.first().map_or((0, ImageMetrics::default()), |image| (image.seed, image.metrics));
    let applied = request.guidance_scale.or(metrics.guidance_scale);
    let cfg_scale = applied.map_or(Value::Null, |scale| Value::from(decimal(scale)));
    let steps = if request.steps != 0 {
        Value::from(request.steps)
    } else if request.strength == 1.0 && !images.is_empty() {
        Value::from(metrics.steps)
    } else {
        Value::Null
    };
    let mut info = Value::object()
        .with("prompt", request.prompt.as_str())
        .with("negative_prompt", request.negative_prompt.as_str())
        .with("seed", seed)
        .with("cfg_scale", cfg_scale.clone())
        .with("width", request.width)
        .with("height", request.height)
        .with("steps", steps.clone())
        .with("sampler_name", SAMPLER)
        .with("version", "gufo");
    if img2img {
        info.set("denoising_strength", request.strength);
    }
    let (mut infotexts, mut prompts, mut negatives, mut seeds, mut details) =
        (Value::array(), Value::array(), Value::array(), Value::array(), Value::array());
    for image in images {
        let mut line = format!("{}\n", request.prompt);
        if !request.negative_prompt.is_empty() {
            let _ = writeln!(line, "Negative prompt: {}", request.negative_prompt);
        }
        if !steps.is_null() {
            let _ = write!(line, "Steps: {}, ", format_general(steps.as_double(0.0)));
        }
        let _ = write!(line, "Sampler: {SAMPLER}, ");
        if let Some(scale) = applied {
            let _ = write!(line, "CFG scale: {}, ", shortest_f32(scale));
        }
        let _ = write!(
            line,
            "Seed: {}, Size: {}x{}, Model: {model}",
            image.seed, request.width, request.height
        );
        if img2img {
            let _ = write!(line, ", Denoising strength: {}", format_number(request.strength));
        }
        line.push_str(", Version: gufo");
        infotexts.push(line);
        prompts.push(request.prompt.as_str());
        negatives.push(request.negative_prompt.as_str());
        seeds.push(image.seed);
        let mut loras = Value::array();
        for lora in &request.loras {
            loras.push(
                Value::object()
                    .with("name", lora.name.as_str())
                    .with("multiplier", decimal(lora.scale)),
            );
        }
        details.push(
            Value::object()
                .with("seed", image.seed)
                .with("steps_run", image.metrics.steps)
                .with("loras", loras)
                .with("total_ms", image.metrics.total_ms),
        );
    }
    info.set("infotexts", infotexts);
    info.set("all_prompts", prompts);
    info.set("all_negative_prompts", negatives);
    info.set("all_seeds", seeds);
    info.set("generation_info", details);
    info.dump().unwrap_or_default()
}

/// The status of a failed generation: invalid arguments 400, a request
/// that does not fit into device memory 503, every other failure 500.
fn failure(error: &ImageError) -> HttpResponse {
    let status = match error {
        ImageError::Failed(error) if error.kind() == ErrorKind::InvalidArgument => 400,
        ImageError::Resource(_) => 503,
        ImageError::Failed(_) => 500,
    };
    self::error(status, error.message())
}

fn generate(request: &HttpRequest, service: &ImageService, img2img: bool) -> HttpResponse {
    // gufo-image-request checks the body as stable-diffusion.cpp's
    // `build_sdapi_img_gen_request` does, with the image service's defaults
    // instead of A1111's processing defaults.
    let api = if img2img { Api::Img2img } else { Api::Txt2img };
    let DecodedImageRequest { request: generation, count, .. } =
        match decode_image_request(api, request, service) {
            Ok(Ok(decoded)) => decoded,
            Ok(Err(rejection)) => return error(rejection.status, &rejection.message),
            Err(failed) => return failure(&failed.into()),
        };
    let run = || -> std::result::Result<Vec<GeneratedImage>, ImageError> {
        validate_image_request(&generation)?;
        service.validate(&generation)?;
        generate_images(
            service,
            generation.clone(),
            count,
            &request.request_id,
            if img2img { "img2img" } else { "txt2img" },
            request.is_cancelled.as_ref(),
            false,
        )
    };
    let images = match run() {
        Ok(images) => images,
        Err(failed) => return failure(&failed),
    };
    let mut encoded = Value::array();
    for image in &images {
        encoded.push(gufo_base64::encode_to_string(&image.png));
    }
    // Not a mistake: A1111 sends `info` as a JSON string.
    let info = info(&generation, img2img, &images, service.model_id());
    // The decoder accepted the body, so it parses.
    let parameters = gufo_core::json::parse(&request.body).unwrap_or(Value::Null);
    reply(
        200,
        &Value::object().with("images", encoded).with("parameters", parameters).with("info", info),
    )
}

fn named(name: &str) -> Value {
    Value::object().with("name", name)
}

fn options(request: &HttpRequest, service: &ImageService) -> HttpResponse {
    if request.method == "POST" {
        // Clients select the loaded checkpoint here; other settings are
        // fixed.
        let body = match gufo_core::json::parse(&request.body) {
            Ok(body) => body,
            Err(parse) => return error(400, &format!("invalid JSON: {}", parse.message())),
        };
        if !body.is_object() {
            return error(400, "request body must be a JSON object");
        }
        if let Some(model) = field(&body, "sd_model_checkpoint")
            && !matches!(model, Value::String(name) if service.serves_model(name))
        {
            return error(
                400,
                &format!("sd_model_checkpoint must name the loaded model {}", service.model_id()),
            );
        }
        return reply(200, &Value::Null);
    }
    reply(
        200,
        &Value::object()
            .with("samples_format", "png")
            .with("sd_model_checkpoint", service.model_id()),
    )
}

/// No previews or step progress: the job count shows whether generation is
/// running, so clients that wait for an idle server do not wait forever.
fn progress(service: &ImageService) -> HttpResponse {
    let state = Value::object()
        .with("skipped", false)
        .with("interrupted", false)
        .with("job", "")
        .with("job_count", service.pending())
        .with("job_no", 0)
        .with("job_timestamp", "0")
        .with("sampling_step", 0)
        .with("sampling_steps", 0);
    reply(
        200,
        &Value::object()
            .with("progress", 0.0)
            .with("eta_relative", 0.0)
            .with("state", state)
            .with("current_image", Value::Null)
            .with("textinfo", Value::Null),
    )
}

/// `IsSdapiPath`.
pub fn is_sdapi_path(path: &str) -> bool {
    path.starts_with(PREFIX)
}

/// `HandleSdapiRequest`: every `/sdapi/v1/*` route of an image server.
pub fn handle_sdapi_request(request: &HttpRequest, service: &ImageService) -> HttpResponse {
    let route = request.path.strip_prefix(PREFIX).unwrap_or_default();
    let (get, post) = (request.method == "GET", request.method == "POST");
    if matches!(route, "txt2img" | "img2img") {
        return if post {
            generate(request, service, route == "img2img")
        } else {
            error(405, &format!("/sdapi/v1/{route} requires POST"))
        };
    }
    if route == "options" {
        return if get || post {
            options(request, service)
        } else {
            error(405, "/sdapi/v1/options requires GET or POST")
        };
    }
    if route == "loras" {
        return handle_image_loras_request(request, service);
    }
    const READ_ROUTES: [&str; 6] =
        ["sd-models", "samplers", "schedulers", "upscalers", "latent-upscale-modes", "progress"];
    if !READ_ROUTES.contains(&route) {
        return error(404, &format!("no sdapi route for {}", request.path));
    }
    if !get {
        return error(405, &format!("{} requires GET", request.path));
    }
    let list = |item: Value| Value::from(vec![item]);
    match route {
        "sd-models" => reply(
            200,
            &list(
                Value::object()
                    .with("title", service.model_id())
                    .with("model_name", service.model_id())
                    .with("filename", service.model_id())
                    .with("hash", Value::Null)
                    .with("sha256", Value::Null)
                    .with("config", Value::Null),
            ),
        ),
        "samplers" => reply(
            200,
            &list(
                named(SAMPLER)
                    .with("aliases", Value::from(vec!["euler".into(), "k_euler".into()]))
                    .with("options", Value::object()),
            ),
        ),
        "schedulers" => reply(200, &list(named("default").with("label", "Default"))),
        // Highres fix is unsupported; "None" is the only choice.
        "upscalers" => reply(
            200,
            &list(
                named("None")
                    .with("model_name", Value::Null)
                    .with("model_path", Value::Null)
                    .with("model_url", Value::Null)
                    .with("scale", 4),
            ),
        ),
        "latent-upscale-modes" => reply(200, &Value::array()),
        _ => progress(service),
    }
}

/// `HandleImageLorasRequest`: `GET /sdapi/v1/loras` lists the registered
/// adapters in registration order, in stable-diffusion.cpp's shape plus
/// their default and active scales.
pub fn handle_image_loras_request(request: &HttpRequest, service: &ImageService) -> HttpResponse {
    if request.method != "GET" {
        return error(405, "/sdapi/v1/loras requires GET");
    }
    let active = service.active_loras();
    // Shortest float text, so 0.8 is listed as 0.8.
    let scale = |loras: &[ImageLora], name: &str| {
        loras
            .iter()
            .find(|lora| lora.name == name)
            .map_or(Value::Null, |lora| Value::from(decimal(lora.scale)))
    };
    let mut body = Value::array();
    for ((name, _), listing) in service.loras().files.iter().zip(service.lora_listings()) {
        let info = service.lora_info(name).cloned().unwrap_or_default();
        let metadata = Value::object()
            .with("format", info.format.as_str())
            .with("targets", info.targets)
            .with("rank", format!("{}-{}", info.min_rank, info.max_rank).as_str());
        body.push(
            Value::object()
                .with("name", name.as_str())
                .with("alias", name.as_str())
                .with("path", listing.path.as_str())
                .with("display_path", listing.display_path.as_str())
                .with("metadata", metadata)
                .with("default_scale", scale(&service.loras().defaults, name))
                .with("active_scale", scale(&active, name)),
        );
    }
    reply(200, &body)
}
