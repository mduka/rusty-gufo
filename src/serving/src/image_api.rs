//! The OpenAI image API over Qwen-Image-2.1: `POST /v1/images/generations`
//! and `POST /v1/images/edits` (`src/serving/api/image_api.cpp`). The A1111
//! API is in [`crate::sdapi`]; both share only the [`ImageService`] and its
//! request decoding ([`decode_image_request`]).
//!
//! The service types live in [`crate::image_service`] and are re-exported
//! here.

use gufo_core::json::Value;
use gufo_core::text::{Error, ErrorKind, Result};
use gufo_image_request::Api;

use crate::http::{HttpRequest, HttpResponse};

pub use crate::image_service::{
    DecodedImageRequest, DeviceLostProbe, GeneratedImage, Image, ImageBackground,
    ImageCapabilities, ImageCodec, ImageError, ImageLora, ImageLoraInfo, ImageLoraListing,
    ImageLoraOptions, ImageLoras, ImageMetrics, ImageRequest, ImageRequestRejection, ImageResult,
    ImageRunner, ImageService, MAX_ENCODED_IMAGE_BYTES, MAX_IMAGE_PIXELS, MAX_IMAGE_SEED,
    decode_image_request, generate_images, random_image_seed, validate_image_request,
    validate_lora_options,
};

fn error(status: u16, message: &str, code: &str) -> HttpResponse {
    let body = Value::object().with(
        "error",
        Value::object()
            .with("message", message)
            .with("type", if status < 500 { "invalid_request_error" } else { "server_error" })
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

fn generate(
    request: &HttpRequest,
    service: &ImageService,
) -> std::result::Result<HttpResponse, ImageError> {
    let edit = request.path == "/v1/images/edits";
    if !edit && !request.header("content-type").starts_with("application/json") {
        return Err(Error::invalid("image generations require application/json").into());
    }
    // gufo-image-request checks the body and loads its images; image
    // decoding errors keep this handler's mapping.
    let api = if edit { Api::Edit } else { Api::Generation };
    let decoded = match decode_image_request(api, request, service)? {
        Ok(decoded) => decoded,
        Err(rejection) => {
            let code = if rejection.status == 404 { "model_not_found" } else { "invalid_request" };
            return Ok(error(rejection.status, &rejection.message, code));
        }
    };
    let DecodedImageRequest { request: mut generation, count, background } = decoded;
    validate_image_request(&generation)?;
    service.validate(&generation)?;
    if background == ImageBackground::Transparent {
        // Qwen-Image-2.1 produces RGBA output when the prompt names the
        // alpha channel (`qwen_image_21::ConditionPrompt`), after the checks.
        generation.prompt = format!(
            "This is an RGBA image with transparency. {} The image has alpha channel and the \
             background is transparent.",
            generation.prompt
        );
    }
    let mut data = Value::array();
    for image in generate_images(
        service,
        generation,
        count,
        &request.request_id,
        if edit { "edit" } else { "generate" },
        request.is_cancelled.as_ref(),
        background == ImageBackground::Opaque,
    )? {
        data.push(Value::object().with("b64_json", gufo_base64::encode_to_string(&image.png)));
    }
    let body = Value::object().with("created", crate::util::unix_time() as f64).with("data", data);
    Ok(HttpResponse::new(200, "OK", body.dump().unwrap_or_default())
        .with_header("Content-Type", "application/json"))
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
