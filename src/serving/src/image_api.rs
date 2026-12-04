//! The OpenAI image API over Qwen-Image-2.1: `POST /v1/images/generations`
//! and `POST /v1/images/edits` (`src/cli/serve/image_api.cpp`). The A1111
//! API is in [`crate::sdapi`]; both share only the [`ImageService`].
//!
//! The service types live in [`crate::image_service`] and are re-exported
//! here.

use gufo_core::json::Value;
use gufo_core::text::{Error, ErrorKind, Result};

use crate::http::{HttpRequest, HttpResponse};
use crate::image_url::{ImageReadBudget, read_image_url};
use crate::multipart::{self, Failure, Limits};

pub use crate::image_service::{
    DeviceLostProbe, GeneratedImage, Image, ImageCapabilities, ImageCodec, ImageError, ImageLora,
    ImageLoraInfo, ImageLoraListing, ImageLoraOptions, ImageLoras, ImageMetrics, ImageRequest,
    ImageResult, ImageRunner, ImageService, MAX_ENCODED_IMAGE_BYTES, MAX_IMAGE_PIXELS,
    MAX_IMAGE_SEED, generate_images, random_image_seed, validate_image_request,
    validate_lora_options,
};

fn error(status: u16, message: &str, code: &str) -> HttpResponse {
    let body = Value::object().with(
        "error",
        Value::object()
            .with("message", message)
            .with(
                "type",
                if status < 500 {
                    "invalid_request_error"
                } else {
                    "server_error"
                },
            )
            .with("code", code)
            .with("param", Value::Null),
    );
    let reason = match status {
        400 => "Bad Request",
        404 => "Not Found",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    HttpResponse::new(status, reason, body.dump().unwrap_or_default())
        .with_header("Content-Type", "application/json")
}

fn parse_json(text: &[u8]) -> Result<Value> {
    gufo_core::json::parse(text).map_err(|e| Error::invalid(e.message()))
}

struct Parsed {
    fields: Value,
    images: Vec<Image>,
}

/// `Multipart`: form fields, with reference images decoded as they arrive.
fn parse_multipart(request: &HttpRequest, codec: &dyn ImageCodec) -> Result<Parsed> {
    let mut parsed = Parsed {
        fields: Value::object(),
        images: Vec::new(),
    };
    let (mut image_bytes, mut image_pixels) = (0usize, 0usize);
    // Keeps the kind of a field error (codec failures need not be 400s).
    let mut failure: Option<Error> = None;
    let form = multipart::parse(
        &request.header("content-type"),
        &request.body,
        Limits {
            max_fields: 32,
            unique_names: false,
        },
        &mut |field| {
            let result = (|| -> Result<()> {
                let data = field.content;
                if field.name == "image" || field.name == "image[]" {
                    if parsed.images.len() == 10
                        || data.len() > MAX_ENCODED_IMAGE_BYTES - image_bytes
                    {
                        return Err(Error::invalid("image inputs exceed 10 images or 20 MiB"));
                    }
                    image_bytes += data.len();
                    let decoded = codec.decode(data)?;
                    image_pixels += decoded.width.max(0) as usize * decoded.height.max(0) as usize;
                    parsed.images.push(decoded);
                    if image_pixels > MAX_IMAGE_PIXELS {
                        return Err(Error::invalid(
                            "reference images exceed 32 megapixels combined",
                        ));
                    }
                    return Ok(());
                }
                if field.name == "mask" {
                    return Err(Error::invalid(
                        "mask uploads are unsupported; provide annotated reference images",
                    ));
                }
                if parsed.fields.contains(&field.name) {
                    return Err(Error::invalid(format!("duplicate field {}", field.name)));
                }
                if data.len() > 64 << 10 {
                    return Err(Error::invalid("multipart field too large"));
                }
                let value = if matches!(
                    field.name.as_str(),
                    "n" | "seed" | "steps" | "stream" | "loras" | "guidance_scale" | "strength"
                ) {
                    parse_json(data)?
                } else {
                    Value::from(String::from_utf8_lossy(data).into_owned())
                };
                parsed.fields.set(&field.name, value);
                Ok(())
            })();
            match result {
                Ok(()) => true,
                Err(error) => {
                    failure = Some(error);
                    false
                }
            }
        },
    );
    match form {
        Ok(()) => {}
        Err(Failure::NotFormData) => {
            return Err(Error::invalid("image edits require multipart/form-data"));
        }
        Err(Failure::Boundary) => return Err(Error::invalid("invalid multipart boundary")),
        Err(Failure::TooManyFields) => return Err(Error::invalid("too many multipart fields")),
        Err(Failure::Malformed(message)) => return Err(Error::invalid(message)),
        Err(Failure::NoMemory) => {
            return Err(Error::runtime("Rust multipart parser failed internally"));
        }
        // Names may repeat here, and only a field error stops the parser.
        Err(Failure::Stopped) => {
            return Err(failure.unwrap_or_else(|| Error::logic("unexpected multipart result")));
        }
        Err(Failure::Duplicate(_)) => return Err(Error::logic("unexpected multipart result")),
    }
    if parsed.images.is_empty() {
        return Err(Error::invalid("image edit requires an image"));
    }
    Ok(parsed)
}

/// `Real`: an optional number in `[low, high]`.
fn real(fields: &Value, name: &str, low: f64, high: f64) -> Result<Option<f64>> {
    let Some(value) = fields.find(name) else {
        return Ok(None);
    };
    let v = value.as_double(0.0);
    if !value.is_number() || !v.is_finite() || v < low || v > high {
        return Err(Error::invalid(format!(
            "{name} must be a number from {} to {}",
            gufo_core::json::format_number(low),
            gufo_core::json::format_number(high)
        )));
    }
    Ok(Some(v))
}

/// `InlineImage`: the `image` member of a JSON generation, base64 or a
/// data URL. URLs are never fetched.
fn inline_image(value: &Value, codec: &dyn ImageCodec) -> Result<Image> {
    if let Value::String(text) = value {
        if text.starts_with("data:") {
            return codec.decode(&read_image_url(text, &mut ImageReadBudget::default())?);
        }
        if let Ok(bytes) =
            gufo_base64::decode_to_vec(text.as_bytes(), true, MAX_ENCODED_IMAGE_BYTES)
        {
            return codec.decode(&bytes);
        }
    }
    Err(Error::invalid("image must be base64 or a data URL"))
}

fn number(fields: &Value, name: &str, fallback: u64, low: u64, high: u64) -> Result<u64> {
    let Some(value) = fields.find(name) else {
        return Ok(fallback);
    };
    let v = value.as_double(0.0);
    if !value.is_number() || !v.is_finite() || v < low as f64 || v > high as f64 || v.floor() != v {
        return Err(Error::invalid(format!("invalid {name}")));
    }
    Ok(v as u64)
}

fn string(fields: &Value, name: &str, fallback: &str) -> Result<String> {
    match fields.find(name) {
        None => Ok(fallback.to_owned()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(_) => Err(Error::invalid(format!("{name} must be a string"))),
    }
}

/// `ParseLoras`: the request's `loras`, or the defaults when it is absent.
fn parse_loras(fields: &Value, service: &ImageService) -> Result<Vec<ImageLora>> {
    let Some(value) = fields.find("loras") else {
        return Ok(service.loras().defaults.clone());
    };
    if !value.is_array() {
        return Err(Error::invalid("loras must be an array"));
    }
    let mut loras = Vec::new();
    for entry in value.items() {
        if !entry.is_object() {
            return Err(Error::invalid("loras entries must be objects"));
        }
        if let Some((key, _)) = entry
            .members()
            .iter()
            .find(|(key, _)| key != "name" && key != "scale")
        {
            return Err(Error::invalid(format!("unsupported LoRA parameter: {key}")));
        }
        let name = match entry.find("name") {
            Some(Value::String(name)) => name.clone(),
            _ => return Err(Error::invalid("LoRA name must be a string")),
        };
        if !service.has_lora(&name) {
            return Err(Error::invalid(format!("unknown LoRA adapter: {name}")));
        }
        let mut scale = 1.0f32;
        if let Some(value) = entry.find("scale") {
            if !value.is_number() {
                return Err(Error::invalid("LoRA scale must be a number"));
            }
            // Checked as a double: an out-of-range double has no float.
            let number = value.as_double(0.0);
            if !number.is_finite() || number.abs() > 10.0 {
                return Err(Error::invalid(
                    "LoRA scale must be finite and at most 10 in magnitude",
                ));
            }
            scale = number as f32;
        }
        loras.push(ImageLora { name, scale });
    }
    Ok(loras)
}

/// A decimal `int` as `std::from_chars` reads it (optional `-`, digits).
fn parse_dimension(text: &str) -> Result<i32> {
    let digits = text.strip_prefix('-').unwrap_or(text);
    if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_digit()) {
        return Err(Error::invalid("invalid image size"));
    }
    text.parse()
        .map_err(|_| Error::invalid("invalid image size"))
}

/// A side of the start image's canvas on the 32-pixel grid.
fn grid(side: i32) -> i32 {
    32.max((f64::from(side) / 32.0).round_ties_even() as i32 * 32)
}

fn generate(
    request: &HttpRequest,
    service: &ImageService,
) -> std::result::Result<HttpResponse, ImageError> {
    let edit = request.path == "/v1/images/edits";
    let Parsed { fields, images } = if edit {
        parse_multipart(request, service.codec().as_ref())?
    } else {
        if !request
            .header("content-type")
            .starts_with("application/json")
        {
            return Err(Error::invalid("image generations require application/json").into());
        }
        Parsed {
            fields: parse_json(&request.body)?,
            images: Vec::new(),
        }
    };
    if !fields.is_object() {
        return Err(Error::invalid("request must be a JSON object").into());
    }
    // As in the other OpenAI-compatible servers, unknown members are
    // ignored.
    if !fields.contains("prompt") {
        return Err(Error::invalid("prompt is required").into());
    }
    let model = string(&fields, "model", service.model_id())?;
    if !service.serves_model(&model) {
        return Ok(error(
            404,
            "requested image model is not loaded",
            "model_not_found",
        ));
    }
    if string(&fields, "response_format", "b64_json")? != "b64_json"
        || string(&fields, "output_format", "png")? != "png"
    {
        return Err(
            Error::invalid("image output supports PNG with response_format b64_json").into(),
        );
    }
    let quality = string(&fields, "quality", "auto")?;
    if !matches!(quality.as_str(), "auto" | "standard" | "high") {
        return Err(Error::invalid(
            "quality must be auto, standard or high; steps are checkpoint-specific",
        )
        .into());
    }
    if fields
        .find("stream")
        .is_some_and(|s| !s.is_bool() || s.as_bool(false))
    {
        return Err(Error::invalid("streaming image responses are unsupported").into());
    }
    string(&fields, "user", "")?;
    let background = string(&fields, "background", "auto")?;
    if !matches!(background.as_str(), "auto" | "transparent" | "opaque") {
        return Err(Error::invalid("background must be auto, opaque or transparent").into());
    }
    let mut generation = ImageRequest {
        prompt: string(&fields, "prompt", "")?,
        images,
        ..ImageRequest::default()
    };
    if background == "transparent" {
        generation.prompt = format!(
            "This is an RGBA image with transparency. {} The image has alpha channel and the \
             background is transparent.",
            generation.prompt
        );
    }
    // Flat extensions, as other OpenAI-compatible image servers name them;
    // multipart edits send them as plain form fields (SDK `extra_body`).
    generation.negative_prompt = string(&fields, "negative_prompt", "")?;
    generation.guidance_scale =
        real(&fields, "guidance_scale", 0.0, 100.0)?.map(|scale| scale as f32);
    generation.strength = real(&fields, "strength", 0.01, 1.0)?.unwrap_or(1.0);
    if !edit && let Some(image) = fields.find("image") {
        generation.init_image = Some(inline_image(image, service.codec().as_ref())?);
    }
    if edit && generation.strength < 1.0 {
        // Below full strength, the first uploaded image is the start image;
        // any further images stay references. `parse_multipart` refuses an
        // edit without images.
        generation.init_image = Some(generation.images.remove(0));
    }
    let size = string(&fields, "size", "auto")?;
    if size == "auto" {
        if let Some(init) = &generation.init_image {
            // Keep the start image's canvas, rounded to the 32-pixel grid.
            generation.width = grid(init.width);
            generation.height = grid(init.height);
        } else if let Some(last) = generation.images.last() {
            let ratio = f64::from(last.width) / f64::from(last.height);
            let w = (1024.0 * 1024.0 * ratio).sqrt();
            generation.width = (w / 32.0).round_ties_even() as i32 * 32;
            generation.height = (w / ratio / 32.0).round_ties_even() as i32 * 32;
        }
    } else {
        let Some((width, height)) = size.split_once('x') else {
            return Err(Error::invalid("size must be WIDTHxHEIGHT or auto").into());
        };
        generation.width = parse_dimension(width)?;
        generation.height = parse_dimension(height)?;
    }
    // Omitted steps keep zero so the runner applies its checkpoint default.
    generation.steps = number(&fields, "steps", 0, 2, 100)? as i32;
    generation.seed = number(&fields, "seed", random_image_seed(), 0, MAX_IMAGE_SEED)?;
    generation.loras = parse_loras(&fields, service)?;
    let count = number(&fields, "n", 1, 1, 10)?;
    validate_image_request(&generation)?;
    service.validate(&generation)?;
    let mut data = Value::array();
    for image in generate_images(
        service,
        generation,
        count as usize,
        &request.request_id,
        if edit { "edit" } else { "generate" },
        request.is_cancelled.as_ref(),
        background == "opaque",
    )? {
        data.push(Value::object().with("b64_json", gufo_base64::encode_to_string(&image.png)));
    }
    let body = Value::object()
        .with("created", crate::util::unix_time() as f64)
        .with("data", data);
    Ok(
        HttpResponse::new(200, "OK", body.dump().unwrap_or_default())
            .with_header("Content-Type", "application/json"),
    )
}

pub fn handle_image_api_request(
    request: &HttpRequest,
    service: &ImageService,
) -> Result<HttpResponse> {
    if request.method != "POST" {
        return Ok(error(400, "image endpoints require POST", "invalid_method"));
    }
    Ok(match generate(request, service) {
        Ok(response) => response,
        Err(ImageError::Failed(failure)) if failure.kind() == ErrorKind::InvalidArgument => {
            error(400, failure.message(), "invalid_request")
        }
        Err(ImageError::Resource(message)) => error(503, &message, "insufficient_gpu_memory"),
        Err(ImageError::Failed(failure)) => {
            error(500, failure.message(), "image_generation_failed")
        }
    })
}
