//! OpenAI-compatible `POST /v1/embeddings` and llama.cpp's `POST /embeddings`
//! over EmbeddingGemma 2 (`src/cli/serve/embeddings_api.cpp`): request
//! validation of text, image, video and audio inputs, named prompts, Matryoshka
//! truncation, float and base64 encodings.

use std::sync::Arc;

use gufo_core::json::Value;
use gufo_core::text::{Error, Result};
use gufo_embedding_request::{Failure, GufoEmbeddingOptions, GufoEmbeddingPart, Host, Outcome};
use gufo_ext_embedding::{
    EmbeddingBatch, EmbeddingInput, EmbeddingPart, EmbeddingPartType, EmbeddingRequestOptions,
    EmbeddingStatus, EmbeddingVideoOptions, MAX_AUDIO, MAX_IMAGE_SOFT_TOKENS, MAX_IMAGES,
    MAX_INPUT_TOKENS, MAX_VIDEOS,
};

use crate::embedding_service::EmbeddingService;
use crate::http::{HttpRequest, HttpResponse};

pub const EMBEDDINGS_API_SCHEMA: &str = "gufo.embeddings-api.v1";

const EMBEDDINGS_PATH: &str = "/v1/embeddings";
// llama.cpp's non-OpenAI routes. Both share one handler there.
const NATIVE_EMBEDDINGS_PATH: &str = "/embeddings";
const LEGACY_EMBEDDING_PATH: &str = "/embedding";

fn reason_phrase(status: u16) -> &'static str {
    match status {
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        499 => "Client Closed Request",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

fn error(status: u16, message: &str, code: &str) -> HttpResponse {
    let root = Value::object().with(
        "error",
        Value::object()
            .with("message", message)
            .with("type", if status < 500 { "invalid_request_error" } else { "server_error" })
            .with("code", code)
            .with("param", Value::Null),
    );
    HttpResponse::new(status, reason_phrase(status), root.dump().unwrap_or_default())
        .with_header("Content-Type", "application/json")
}

fn bad_request(message: &str, code: &str) -> HttpResponse {
    error(400, message, code)
}

/// Little-endian IEEE-754 binary32, as OpenAI's base64 format specifies.
fn encode_base64_floats(values: &[f32]) -> String {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    gufo_base64::encode_to_string(&bytes)
}

/// `std::to_chars(float)`: the shortest digits that parse back to the same
/// float, in fixed or scientific notation, whichever is shorter (fixed on a
/// tie); exponents have a sign and at least two digits.
pub(crate) fn format_f32(value: f32) -> String {
    if value == 0.0 {
        return if value.is_sign_negative() { "-0" } else { "0" }.into();
    }
    let sign = if value < 0.0 { "-" } else { "" };
    let scientific = format!("{:e}", value.abs());
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((scientific.as_str(), "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let digits = digits.trim_end_matches('0');
    let digits = if digits.is_empty() { "0" } else { digits };

    let mut sci = String::from(sign);
    sci.push_str(&digits[..1]);
    if digits.len() > 1 {
        sci.push('.');
        sci.push_str(&digits[1..]);
    }
    sci.push('e');
    sci.push(if exponent < 0 { '-' } else { '+' });
    sci.push_str(&format!("{:02}", exponent.unsigned_abs()));

    let count = digits.len() as i32;
    let mut fixed = String::from(sign);
    if exponent >= count - 1 {
        // An integer: its exact value, which f32 holds below 2^128.
        fixed.push_str(&format!("{}", value.abs() as f64 as u128));
    } else if exponent >= 0 {
        let split = (exponent + 1) as usize;
        fixed.push_str(&digits[..split]);
        fixed.push('.');
        fixed.push_str(&digits[split..]);
    } else {
        fixed.push_str("0.");
        for _ in 0..(-exponent - 1) {
            fixed.push('0');
        }
        fixed.push_str(digits);
    }
    if fixed.len() <= sci.len() { fixed } else { sci }
}

/// The shortest decimal text of every value, as a JSON array.
pub(crate) fn append_floats(out: &mut String, values: &[f32]) {
    out.push('[');
    for (index, &value) in values.iter().enumerate() {
        if index != 0 {
            out.push(',');
        }
        out.push_str(&format_f32(value));
    }
    out.push(']');
}

/// Matryoshka truncation keeps the leading components and renormalises
/// them. The service has already checked that the prefix has a usable norm.
fn truncate_and_normalize(full: &[f32], dimensions: usize) -> Vec<f32> {
    let sum: f64 = full[..dimensions].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let scale = 1.0 / sum.sqrt();
    full[..dimensions].iter().map(|&v| (f64::from(v) * scale) as f32).collect()
}

// The decoder's limits are the service's.
const _: () = assert!(
    gufo_embedding_request::MAX_IMAGES == MAX_IMAGES
        && gufo_embedding_request::MAX_AUDIO == MAX_AUDIO
        && gufo_embedding_request::MAX_VIDEOS == MAX_VIDEOS
        && gufo_embedding_request::MAX_IMAGE_SOFT_TOKENS == MAX_IMAGE_SOFT_TOKENS as usize
);

/// What the Rust decoder (gufo-embedding-request) asks and reports.
struct Decoder<'a> {
    service: &'a EmbeddingService,
    inputs: Vec<EmbeddingInput>,
}

/// The decoder passes the body's strings and the service's prompts, both
/// UTF-8.
fn text(bytes: &[u8]) -> Outcome<String> {
    String::from_utf8(bytes.to_vec()).map_err(|_| Failure::Internal)
}

impl Host for Decoder<'_> {
    fn serves_model(&mut self, name: &str) -> Outcome<bool> {
        Ok(self.service.serves_model(name))
    }

    fn prompt(&mut self, name: &[u8]) -> Outcome<Option<Vec<u8>>> {
        Ok(self.service.prompt(&text(name)?).map(|prefix| prefix.as_bytes().to_vec()))
    }

    fn input(&mut self) -> Outcome<()> {
        self.inputs.push(EmbeddingInput::default());
        Ok(())
    }

    fn part(&mut self, kind: GufoEmbeddingPart, value: &[u8]) -> Outcome<()> {
        // A part outside an input is a decoder bug.
        let input = self.inputs.last_mut().ok_or(Failure::Internal)?;
        let value = text(value)?;
        input.content.push(match kind {
            GufoEmbeddingPart::Text => EmbeddingPart::text(value),
            GufoEmbeddingPart::Image => EmbeddingPart { kind: EmbeddingPartType::Image, value },
            GufoEmbeddingPart::Audio => EmbeddingPart { kind: EmbeddingPartType::Audio, value },
            GufoEmbeddingPart::Video => EmbeddingPart { kind: EmbeddingPartType::Video, value },
            GufoEmbeddingPart::JpegBase64 => EmbeddingPart {
                kind: EmbeddingPartType::Image,
                value: format!("data:image/jpeg;base64,{value}"),
            },
        });
        Ok(())
    }
}

/// `native` selects llama.cpp's `POST /embeddings` request and response
/// form.
fn embed(request: &HttpRequest, service: &EmbeddingService, native: bool) -> Result<HttpResponse> {
    // The Rust decoder checks the body and reports its inputs; the route and
    // the request option defaults go in, the decoded values come out.
    let defaults = EmbeddingRequestOptions::default();
    let decoded = GufoEmbeddingOptions {
        native: u8::from(native),
        base64: 0,
        truncate: u8::from(defaults.truncate),
        video_timestamps: u8::from(defaults.video.timestamps),
        video_truncate_overflow: u8::from(defaults.video.truncate_overflow),
        image_soft_tokens: defaults.image_soft_tokens,
        video_max_soft_tokens: defaults.video.max_soft_tokens,
        dimensions: 0,
        video_max_frames: defaults.video.max_frames as u64,
        video_fps: defaults.video.fps,
    };
    let mut decoder = Decoder { service, inputs: Vec::new() };
    let decoded = match gufo_embedding_request::decode(
        &request.body,
        service.default_prompt_name().as_bytes(),
        decoded,
        &mut decoder,
    ) {
        Ok(decoded) => decoded,
        Err(Failure::Rejected(rejection)) => {
            let status = u16::try_from(rejection.status)
                .map_err(|_| Error::runtime("embedding decoder rejected with a bad status"))?;
            return Ok(error(status, &rejection.message, rejection.code));
        }
        // libstdc++'s `std::bad_alloc::what()`, which C++ throws.
        Err(Failure::NoMemory) => return Err(Error::runtime("std::bad_alloc")),
        Err(Failure::Stopped | Failure::Internal) => {
            return Err(Error::runtime("embedding decoder failed"));
        }
    };
    let native = decoded.native != 0;
    let base64 = decoded.base64 != 0;
    // 0 means the model's full width.
    let dimensions = decoded.dimensions as usize;
    let inputs = decoder.inputs;
    let options = EmbeddingRequestOptions {
        truncate: decoded.truncate != 0,
        image_soft_tokens: decoded.image_soft_tokens,
        video: EmbeddingVideoOptions {
            fps: decoded.video_fps,
            max_frames: decoded.video_max_frames as usize,
            timestamps: decoded.video_timestamps != 0,
            truncate_overflow: decoded.video_truncate_overflow != 0,
            max_soft_tokens: decoded.video_max_soft_tokens,
        },
    };
    Ok(respond(request, service, &inputs, &options, Encoding { native, base64, dimensions }))
}

/// The response form the request chose.
struct Encoding {
    native: bool,
    base64: bool,
    /// 0 means the model's full width.
    dimensions: usize,
}

/// Embeds the decoded `inputs` and encodes the response.
fn respond(
    request: &HttpRequest,
    service: &EmbeddingService,
    inputs: &[EmbeddingInput],
    options: &EmbeddingRequestOptions,
    encoding: Encoding,
) -> HttpResponse {
    let Encoding { native, base64, dimensions } = encoding;
    let mut batch = EmbeddingBatch::default();
    let mut message = String::new();
    match service.embed_inputs(
        inputs,
        request.is_cancelled.clone(),
        &mut batch,
        &mut message,
        options,
        dimensions,
    ) {
        EmbeddingStatus::Ok => {}
        EmbeddingStatus::Cancelled => {
            return error(499, "embedding request cancelled", "cancelled");
        }
        EmbeddingStatus::InputTooLong => {
            return bad_request(
                &format!(
                    "input at index {} exceeds the {MAX_INPUT_TOKENS}-token context window",
                    batch.failed_index
                ),
                "context_length_exceeded",
            );
        }
        EmbeddingStatus::InvalidVideoInput => {
            return bad_request(&message, "invalid_video_input");
        }
        EmbeddingStatus::InvalidAudioInput => {
            return bad_request(&message, "invalid_audio_input");
        }
        EmbeddingStatus::InvalidInput => {
            return bad_request(
                if message.is_empty() { "invalid embedding input" } else { &message },
                "invalid_image_input",
            );
        }
        EmbeddingStatus::Failed => {
            return error(
                500,
                if message.is_empty() { "embedding failed" } else { &message },
                "embedding_failed",
            );
        }
        EmbeddingStatus::DeviceLost => {
            return error(503, "GPU device lost; restart the server", "device_lost");
        }
    }
    let prompt_tokens: usize = batch.token_counts.iter().sum();

    // llama.cpp's native form is a bare array whose items nest the pooled
    // vector in a one-element list, without model or usage.
    let mut body = String::from(if native { "[" } else { r#"{"object":"list","data":["# });
    for (index, full) in batch.embeddings.iter().enumerate() {
        let truncated;
        let mut values: &[f32] = full;
        if dimensions != 0 && dimensions < values.len() {
            truncated = truncate_and_normalize(values, dimensions);
            values = &truncated;
        }
        if index != 0 {
            body.push(',');
        }
        if native {
            body.push_str(&format!(r#"{{"index":{index},"embedding":["#));
            append_floats(&mut body, values);
            body.push_str("]}");
            continue;
        }
        body.push_str(&format!(r#"{{"object":"embedding","index":{index},"embedding":"#));
        if base64 {
            body.push('"');
            body.push_str(&encode_base64_floats(values));
            body.push('"');
        } else {
            append_floats(&mut body, values);
        }
        body.push('}');
    }
    if native {
        body.push(']');
    } else {
        let model = Value::from(service.model_id()).dump().unwrap_or_default();
        body.push_str(&format!(
            r#"],"model":{model},"usage":{{"prompt_tokens":{prompt_tokens},"total_tokens":{prompt_tokens}}}}}"#
        ));
    }

    let mut response = HttpResponse::new(200, "OK", body)
        .with_header("Content-Type", "application/json")
        .with_header("X-Gufo-Schema", EMBEDDINGS_API_SCHEMA)
        .with_header("X-Gufo-Embedding-Backend", service.backend_name());
    response.log_details = format!(
        "model={} inputs={} prompt_tokens={prompt_tokens} dimensions={} encoding_format={}{}",
        service.model_id(),
        inputs.len(),
        if dimensions != 0 { dimensions } else { batch.embeddings[0].len() },
        if base64 { "base64" } else { "float" },
        if native { " shape=llama.cpp" } else { "" }
    );
    response
}

pub fn is_embeddings_api_path(path: &str) -> bool {
    matches!(path, EMBEDDINGS_PATH | NATIVE_EMBEDDINGS_PATH | LEGACY_EMBEDDING_PATH)
}

/// `POST /v1/embeddings`, and llama.cpp's `POST /embeddings` and
/// `POST /embedding`; other methods answer 405.
pub fn handle_embeddings_api_request(
    request: &HttpRequest,
    service: &Arc<EmbeddingService>,
) -> Result<HttpResponse> {
    if is_embeddings_api_path(&request.path) && request.method == "POST" {
        return embed(request, service, request.path != EMBEDDINGS_PATH);
    }
    Ok(error(
        405,
        "HTTP method is not supported for this embeddings endpoint",
        "method_not_allowed",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_format_like_to_chars() {
        for (value, expected) in [
            (0.0f32, "0"),
            (-0.0, "-0"),
            (1.0, "1"),
            (-1.0, "-1"),
            (0.5, "0.5"),
            (0.1, "0.1"),
            (0.012_345_67, "0.01234567"),
            (1.2e-5, "1.2e-05"),
            (0.0001, "1e-04"),
            (0.001, "0.001"),
            (123_456_790.0, "123456792"),
            (1e10, "1e+10"),
            (3.402_823_5e38, "3.4028235e+38"),
            (-0.333_333_34, "-0.33333334"),
        ] {
            assert_eq!(format_f32(value), expected, "{value}");
        }
        for value in [0.1f32, -0.023_456_78, 1.0e-7, 0.999_999_9, 7.0e-3] {
            assert_eq!(format_f32(value).parse::<f32>().unwrap_or(f32::NAN), value);
        }
    }

    #[test]
    fn base64_pads_like_rfc_4648() {
        assert_eq!(encode_base64_floats(&[]), "");
        assert_eq!(encode_base64_floats(&[1.0]), "AACAPw==");
    }
}
