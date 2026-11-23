//! The AUTOMATIC1111 Stable Diffusion WebUI API (`/sdapi/v1/*`) in the
//! dialect of stable-diffusion.cpp's server (`src/cli/serve/sdapi.cpp`). It
//! has its own request schema, responses and `{"error": ...}` errors; it
//! shares only the [`ImageService`] with the OpenAI image API and never
//! translates fields between the two.

use std::fmt::Write as _;

use gufo_core::json::{Value, format_number};
use gufo_core::text::{Error, ErrorKind, Result};

use crate::http::{HttpRequest, HttpResponse};
use crate::image_service::{
    GeneratedImage, Image, ImageError, ImageLora, ImageMetrics, ImageRequest, ImageService,
    MAX_ENCODED_IMAGE_BYTES, MAX_IMAGE_SEED, decimal, generate_images, random_image_seed,
    shortest_f32, validate_image_request,
};
use crate::image_url::{ImageReadBudget, read_image_url};
use crate::metrics::format_general;

/// The OpenAI route's `n` cap; stable-diffusion.cpp has none.
const MAX_BATCH_SIZE: i64 = 10;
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

fn text(body: &Value, name: &str) -> Result<String> {
    match field(body, name) {
        None => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(_) => Err(Error::invalid(format!("{name} must be a string"))),
    }
}

fn real(body: &Value, name: &str) -> Result<Option<f64>> {
    let Some(value) = field(body, name) else {
        return Ok(None);
    };
    let number = value.as_double(0.0);
    if !value.is_number() || !number.is_finite() {
        return Err(Error::invalid(format!("{name} must be a number")));
    }
    Ok(Some(number))
}

fn integer(body: &Value, name: &str, low: i64, high: i64) -> Result<Option<i64>> {
    let Some(value) = real(body, name)? else {
        return Ok(None);
    };
    if value.floor() != value || value < low as f64 || value > high as f64 {
        return Err(Error::invalid(format!(
            "{name} must be an integer from {low} to {high}"
        )));
    }
    Ok(Some(value as i64))
}

/// `InitImage`: plain base64 or a base64 data URL; URLs are never fetched.
fn init_image(value: &Value, service: &ImageService) -> Result<Image> {
    if let Value::String(text) = value {
        if text.starts_with("data:") {
            return service
                .codec()
                .decode(&read_image_url(text, &mut ImageReadBudget::default())?);
        }
        if let Ok(bytes) =
            gufo_base64::decode_to_vec(text.as_bytes(), true, MAX_ENCODED_IMAGE_BYTES)
        {
            return service.codec().decode(&bytes);
        }
    }
    Err(Error::invalid(
        "init_images entries must be base64 images or data URLs",
    ))
}

/// `InitCanvas`: the init image's canvas on the 32-pixel grid, scaled down
/// to fit the 4096-pixel side and 4.5-megapixel limits.
fn init_canvas(width: i32, height: i32) -> (i32, i32) {
    const MAX_PIXELS: f64 = 4_718_592.0;
    const MAX_SIDE: f64 = 4096.0;
    let (w, h) = (f64::from(width), f64::from(height));
    let scale = 1.0f64
        .min((MAX_PIXELS / w / h).sqrt())
        .min(MAX_SIDE / w)
        .min(MAX_SIDE / h);
    let grid = |side: i32, down: bool| {
        let units = f64::from(side) * scale / 32.0;
        32 * 1.max(if down {
            units.floor() as i32
        } else {
            units.round_ties_even() as i32
        })
    };
    let (mut w, mut h) = (grid(width, false), grid(height, false));
    if f64::from(w) > MAX_SIDE
        || f64::from(h) > MAX_SIDE
        || f64::from(w) * f64::from(h) > MAX_PIXELS
    {
        (w, h) = (grid(width, true), grid(height, true));
    }
    (w, h)
}

/// `Loras`: `lora` as in stable-diffusion.cpp. An array (even empty)
/// replaces the server defaults, non-object entries are skipped and
/// repeated paths sum their multipliers. High-noise entries select the
/// second stage of two-stage models; single-stage models validate and skip
/// them.
fn loras(body: &Value, service: &ImageService) -> Result<Vec<ImageLora>> {
    let Some(value) = body.find("lora").filter(|value| value.is_array()) else {
        return Ok(service.loras().defaults.clone());
    };
    let listings = service.lora_listings();
    let mut sums: Vec<(String, f64)> = Vec::new();
    for entry in value.items() {
        if !entry.is_object() {
            continue;
        }
        let path = text(entry, "path")?;
        if path.is_empty() {
            return Err(Error::invalid("lora.path required"));
        }
        let Some(index) = listings.iter().position(|listing| listing.path == path) else {
            return Err(Error::invalid(format!("invalid lora path: {path}")));
        };
        let multiplier = real(entry, "multiplier")?.unwrap_or(1.0);
        let high_noise = field(entry, "is_high_noise");
        if high_noise.is_some_and(|value| !value.is_bool()) {
            return Err(Error::invalid("lora.is_high_noise must be a boolean"));
        }
        if high_noise.is_some_and(|value| value.as_bool(false)) {
            continue;
        }
        let name = &service.loras().files[index].0;
        match sums.iter_mut().find(|(sum, _)| sum == name) {
            Some((_, sum)) => *sum += multiplier,
            None => sums.push((name.clone(), multiplier)),
        }
    }
    let mut loras = Vec::with_capacity(sums.len());
    for (name, multiplier) in sums {
        // Checked as a double: an out-of-range double has no float.
        if !multiplier.is_finite() || multiplier.abs() > 10.0 {
            return Err(Error::invalid(
                "lora multiplier must be finite and at most 10 in magnitude",
            ));
        }
        loras.push(ImageLora {
            name,
            scale: multiplier as f32,
        });
    }
    Ok(loras)
}

struct Generation {
    request: ImageRequest,
    count: usize,
}

/// `Parse`: stable-diffusion.cpp's `build_sdapi_img_gen_request`, with the
/// image service's defaults instead of A1111's processing defaults.
fn parse(body: &Value, service: &ImageService, img2img: bool) -> Result<Generation> {
    let mut generation = ImageRequest {
        prompt: text(body, "prompt")?,
        ..ImageRequest::default()
    };
    if generation.prompt.is_empty() {
        return Err(Error::invalid("prompt required"));
    }
    generation.negative_prompt = text(body, "negative_prompt")?;
    if let Some(scale) = real(body, "cfg_scale")? {
        if !(0.0..=100.0).contains(&scale) {
            return Err(Error::invalid("cfg_scale must be from 0 to 100"));
        }
        generation.guidance_scale = Some(scale as f32);
    }
    // Omitted steps keep zero so the runner applies its checkpoint default.
    generation.steps = integer(body, "steps", 2, 100)?.unwrap_or(0) as i32;
    // Any negative seed is random, as -1 is in A1111.
    const SEED_BOUND: i64 = MAX_IMAGE_SEED as i64;
    let seed = integer(body, "seed", -SEED_BOUND, SEED_BOUND)?.unwrap_or(-1);
    generation.seed = u64::try_from(seed).unwrap_or_else(|_| random_image_seed());
    let count = integer(body, "batch_size", 1, MAX_BATCH_SIZE)?.unwrap_or(1) as usize;
    let mut sides = [None, None];
    for (name, side) in ["width", "height"].into_iter().zip(&mut sides) {
        let value = real(body, name)?;
        if value.is_some_and(|value| value <= 0.0) {
            return Err(Error::invalid("width and height must be positive"));
        }
        if value.is_some() {
            *side = integer(body, name, 1, 65536)?.map(|value| value as i32);
        }
    }
    let [width, height] = sides;
    generation.loras = loras(body, service)?;
    if img2img {
        let Some(images) = field(body, "init_images").filter(|v| v.is_array() && !v.is_empty())
        else {
            return Err(Error::invalid("init_images required"));
        };
        if field(body, "mask").is_some() {
            return Err(Error::invalid("mask (inpainting) is not supported"));
        }
        // Only the first entry is used, as in stable-diffusion.cpp.
        let init = init_image(&images.items()[0], service)?;
        // Omitted or negative values use sd.cpp's and A1111's 0.75; the
        // pipeline needs at least 0.01.
        generation.strength = match real(body, "denoising_strength")? {
            Some(strength) if strength >= 0.0 => strength.clamp(0.01, 1.0),
            _ => 0.75,
        };
        let (w, h) = init_canvas(init.width, init.height);
        // A single given side keeps the init image's aspect ratio; an
        // extreme ratio saturates and the size checks refuse it.
        let other = |side: i32, from: i32, to: i32| {
            32.max(
                ((f64::from(side) * f64::from(to) / f64::from(from) / 32.0).round_ties_even()
                    as i32)
                    .saturating_mul(32),
            )
        };
        let (iw, ih) = (init.width, init.height);
        generation.width =
            width.unwrap_or_else(|| height.map_or(w, |height| other(height, ih, iw)));
        generation.height = height.unwrap_or_else(|| width.map_or(h, |width| other(width, iw, ih)));
        generation.init_image = Some(init);
    } else {
        if let Some(width) = width {
            generation.width = width;
        }
        if let Some(height) = height {
            generation.height = height;
        }
    }
    Ok(Generation {
        request: generation,
        count,
    })
}

/// `Info`: stable-diffusion.cpp's `prepare_info_field`, an A1111 `info`
/// object. Values a request left to the model come from the runner's
/// metrics, or are null when it does not report them (`cfg_scale`; `steps`
/// below full strength).
fn info(request: &ImageRequest, img2img: bool, images: &[GeneratedImage], model: &str) -> String {
    let (seed, metrics) = images
        .first()
        .map_or((0, ImageMetrics::default()), |image| {
            (image.seed, image.metrics)
        });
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
    let (mut infotexts, mut prompts, mut negatives, mut seeds, mut details) = (
        Value::array(),
        Value::array(),
        Value::array(),
        Value::array(),
        Value::array(),
    );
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
            let _ = write!(
                line,
                ", Denoising strength: {}",
                format_number(request.strength)
            );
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
    if request.body.is_empty() {
        return error(400, "empty body");
    }
    let body = match gufo_core::json::parse(&request.body) {
        Ok(body) => body,
        Err(parse) => return error(400, &format!("invalid JSON: {}", parse.message())),
    };
    if !body.is_object() {
        return error(400, "request body must be a JSON object");
    }
    let run = || -> std::result::Result<(Generation, Vec<GeneratedImage>), ImageError> {
        let parsed = parse(&body, service, img2img)?;
        validate_image_request(&parsed.request)?;
        service.validate(&parsed.request)?;
        let images = generate_images(
            service,
            parsed.request.clone(),
            parsed.count,
            &request.request_id,
            if img2img { "img2img" } else { "txt2img" },
            request.is_cancelled.as_ref(),
            false,
        )?;
        Ok((parsed, images))
    };
    let (parsed, images) = match run() {
        Ok(generated) => generated,
        Err(error) => return failure(&error),
    };
    let mut encoded = Value::array();
    for image in &images {
        encoded.push(gufo_base64::encode_to_string(&image.png));
    }
    // Not a mistake: A1111 sends `info` as a JSON string.
    let info = info(&parsed.request, img2img, &images, service.model_id());
    reply(
        200,
        &Value::object()
            .with("images", encoded)
            .with("parameters", body)
            .with("info", info),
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
                &format!(
                    "sd_model_checkpoint must name the loaded model {}",
                    service.model_id()
                ),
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
    const READ_ROUTES: [&str; 6] = [
        "sd-models",
        "samplers",
        "schedulers",
        "upscalers",
        "latent-upscale-modes",
        "progress",
    ];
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
                    .with(
                        "aliases",
                        Value::from(vec!["euler".into(), "k_euler".into()]),
                    )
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
            .with(
                "rank",
                format!("{}-{}", info.min_rank, info.max_rank).as_str(),
            );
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_canvas_fits_the_limits() {
        assert_eq!(init_canvas(100, 60), (96, 64));
        assert_eq!(init_canvas(4200, 40), (4096, 32));
        assert_eq!(init_canvas(2, 2), (32, 32));
        let (w, h) = init_canvas(5000, 5000);
        assert!(w <= 4096 && h <= 4096 && w * h <= 4_718_592, "{w}x{h}");
    }
}
