//! `POST /v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking` and
//! `/v2/rerank` (`src/serving/api/rerank_api.cpp`), in llama.cpp's Jina form
//! (`query` and `documents`) and its TEI form (`query` and `texts`): request
//! validation, `top_n`, sorting, `usage` and the two response forms over the
//! rerank service.

use gufo_core::json::{self, Value};
use gufo_ext_rerank::{
    EmbeddingPart, EmbeddingPartType, RerankInput, RerankRequestOptions, RerankScores, RerankStatus,
};

use crate::embeddings_api::format_f32;
use crate::http::{HttpRequest, HttpResponse};
use crate::rerank_service::{MAX_DOCUMENTS, RerankService};

pub const RERANK_API_SCHEMA: &str = "gufo.rerank-api.v1";

// llama-server's four routes share one handler there; llama-swap forwards all
// four. `/v2/rerank` is Cohere's v2 route, which vLLM also serves; Cohere's
// SDK v2 and the clients built on it (LangChain, LlamaIndex, LiteLLM) post
// there and read the Jina form's `results`.
const RERANK_PATH: &str = "/v1/rerank";
const RERANKING_PATH: &str = "/v1/reranking";
const NATIVE_RERANK_PATH: &str = "/rerank";
const NATIVE_RERANKING_PATH: &str = "/reranking";
const COHERE_V2_RERANK_PATH: &str = "/v2/rerank";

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

/// A refusal, boxed: the response is large and travels in `Err`s.
type Rejection = Box<HttpResponse>;

fn error(status: u16, message: &str, code: &str) -> Rejection {
    let root = Value::object().with(
        "error",
        Value::object()
            .with("message", message)
            .with("type", if status < 500 { "invalid_request_error" } else { "server_error" })
            .with("code", code)
            .with("param", Value::Null),
    );
    Box::new(
        HttpResponse::new(status, reason_phrase(status), root.dump().unwrap_or_default())
            .with_header("Content-Type", "application/json"),
    )
}

fn bad_request(message: &str, code: &str) -> Rejection {
    error(400, message, code)
}

/// The member's value, or `None` when it is absent or null (`Optional`).
fn optional<'v>(root: &'v Value, name: &str) -> Option<&'v Value> {
    root.find(name).filter(|value| !value.is_null())
}

/// A JSON string literal.
fn string_json(text: &str) -> String {
    Value::from(text).dump().unwrap_or_default()
}

fn part(kind: EmbeddingPartType, value: impl Into<String>) -> EmbeddingPart {
    EmbeddingPart { kind, value: value.into() }
}

/// The source of an `input_video` or `input_audio` part: its `data`, else its
/// `url`, both strings; `format` is also allowed for audio and ignored, as in
/// `/v1/embeddings`. `None` when the part is malformed (`MediaSource`).
fn media_source<'v>(part: &'v Value, key: &str, allow_format: bool) -> Option<&'v Value> {
    let media = part.find(key)?;
    if part.len() != 2 || !media.is_object() {
        return None;
    }
    for (name, value) in media.members() {
        if (name != "data" && name != "url" && (!allow_format || name != "format"))
            || !value.is_string()
        {
            return None;
        }
    }
    media.find("data").or_else(|| media.find("url")).filter(|source| !source.str().is_empty())
}

/// The parts of a `{"content": [...]}` query or document, in order: the text,
/// `image_url`, `input_video` and `input_audio` parts `/v1/embeddings` takes,
/// and vLLM's `video_url` parts. The model decides which kinds it scores
/// (`PartsOf`).
fn parts_of(content: &Value, what: &str, input: &mut RerankInput) -> Result<(), Rejection> {
    if !content.is_array() || content.items().is_empty() {
        return Err(bad_request(
            &format!("{what} 'content' must be a non-empty array"),
            "invalid_parameter_type",
        ));
    }
    for item in content.items() {
        let kind = if item.is_object() { item.member_str("type", "") } else { String::new() };
        match kind.as_str() {
            "text" => {
                let text = item.find("text").filter(|text| item.len() == 2 && text.is_string());
                let Some(text) = text else {
                    return Err(bad_request(
                        "text parts require a 'text' string",
                        "invalid_parameter_type",
                    ));
                };
                input.content.push(EmbeddingPart::text(text.str()));
            }
            // `video_url` is vLLM's spelling for Qwen3-VL-Reranker videos.
            "image_url" | "video_url" => {
                let media = item.find(&kind);
                let url =
                    media.filter(|media| media.is_object()).and_then(|media| media.find("url"));
                let valid = item.len() == 2
                    && url.is_some_and(|url| url.is_string() && !url.str().is_empty())
                    && media.is_some_and(|media| media.len() == 1);
                let (Some(url), true) = (url, valid) else {
                    let noun = if kind == "image_url" { "image" } else { "video" };
                    return Err(bad_request(
                        &format!("{noun} parts require '{kind}': {{'url': '...'}}"),
                        "invalid_parameter_type",
                    ));
                };
                let kind = if kind == "image_url" {
                    EmbeddingPartType::Image
                } else {
                    EmbeddingPartType::Video
                };
                input.content.push(part(kind, url.str()));
            }
            "input_video" => {
                let Some(source) = media_source(item, "input_video", false) else {
                    return Err(bad_request(
                        "video parts require 'input_video': {'data' or 'url': '...'}",
                        "invalid_parameter_type",
                    ));
                };
                input.content.push(part(EmbeddingPartType::Video, source.str()));
            }
            "input_audio" => {
                let Some(source) = media_source(item, "input_audio", true) else {
                    return Err(bad_request(
                        "audio parts require 'input_audio': {'data' or 'url': '...'}",
                        "invalid_parameter_type",
                    ));
                };
                input.content.push(part(EmbeddingPartType::Audio, source.str()));
            }
            _ if item.is_object() => {
                return Err(bad_request(
                    &format!("unsupported rerank content type: {kind}"),
                    "unsupported_input",
                ));
            }
            _ => {
                return Err(bad_request("content parts must be objects", "invalid_parameter_type"));
            }
        }
    }
    if input.content.iter().all(|part| part.value.is_empty()) {
        return Err(bad_request(&format!("{what} 'content' must not be empty"), "empty_input"));
    }
    Ok(())
}

/// An image given as llama-server's and Jina's `image` member: a URL, a data
/// URL, or raw base64, which becomes a data URL as in `/v1/embeddings`'
/// `multimodal_data` (the image reader identifies the format by its bytes)
/// (`ImageSource`).
fn image_source(value: &str) -> String {
    if value.starts_with("data:") || value.contains("://") {
        value.to_owned()
    } else {
        format!("data:image/jpeg;base64,{value}")
    }
}

/// Appends the strings of llama-server's `text` or `image` member, a string
/// or an array of strings, as parts of `kind` (`AppendStrings`).
fn append_strings(member: &Value, kind: EmbeddingPartType, input: &mut RerankInput) -> bool {
    let mut append = |item: &Value| {
        if !item.is_string() || (kind == EmbeddingPartType::Image && item.str().is_empty()) {
            return false;
        }
        let value = if kind == EmbeddingPartType::Image {
            image_source(item.str())
        } else {
            item.str().to_owned()
        };
        input.content.push(part(kind, value));
        true
    };
    if member.is_string() {
        return append(member);
    }
    if !member.is_array() || member.items().is_empty() {
        return false;
    }
    member.items().iter().all(append)
}

/// A query or document: a string; llama-server's `{"text": ..., "image":
/// ...}` object, where each member is a string or an array of strings and
/// the images follow the text, as llama-server orders them; or a
/// `{"content": [...]}` object of parts (see [`parts_of`]). Any other
/// member, such as `video`, is rejected (`InputOf`).
fn input_of(value: &Value, what: &str) -> Result<RerankInput, Rejection> {
    let mut input = RerankInput::default();
    if value.is_string() {
        input.content.push(EmbeddingPart::text(value.str()));
        return Ok(input);
    }
    if value.is_object() {
        if let Some(content) = optional(value, "content") {
            if value.members().iter().any(|(key, member)| key != "content" && !member.is_null()) {
                return Err(bad_request(
                    &format!("{what} takes 'text' and 'image' or 'content', not both"),
                    "invalid_parameter_type",
                ));
            }
            parts_of(content, what, &mut input)?;
            return Ok(input);
        }
        if let Some((key, _)) = value
            .members()
            .iter()
            .find(|(key, member)| key != "text" && key != "image" && !member.is_null())
        {
            return Err(bad_request(
                &format!(
                    "{what} member '{key}' is not supported; send videos and audio as 'content' \
                     parts"
                ),
                "unsupported_input",
            ));
        }
        let text = optional(value, "text");
        let image = optional(value, "image");
        if let Some(text) = text
            && !append_strings(text, EmbeddingPartType::Text, &mut input)
        {
            return Err(bad_request(
                &format!("{what} 'text' must be a string or a non-empty array of strings"),
                "invalid_parameter_type",
            ));
        }
        if let Some(image) = image
            && !append_strings(image, EmbeddingPartType::Image, &mut input)
        {
            return Err(bad_request(
                &format!("{what} 'image' must be a non-empty string or a non-empty array of them"),
                "invalid_parameter_type",
            ));
        }
        if text.is_some() || image.is_some() {
            return Ok(input);
        }
    }
    Err(bad_request(
        &format!(
            "{what} must be a string or an object with 'text' and 'image' members or a 'content' \
             array"
        ),
        "invalid_parameter_type",
    ))
}

/// The text parts of `input`, joined, as TEI's `return_text` returns them
/// (`TextOf`).
fn text_of(input: &RerankInput) -> String {
    input
        .content
        .iter()
        .filter(|part| part.kind == EmbeddingPartType::Text)
        .map(|part| part.value.as_str())
        .collect()
}

/// A boolean member, `None` when absent or null.
fn optional_bool(root: &Value, name: &str) -> Result<Option<bool>, Rejection> {
    match optional(root, name) {
        None => Ok(None),
        Some(value) if value.is_bool() => Ok(Some(value.as_bool(false))),
        Some(_) => {
            Err(bad_request(&format!("'{name}' must be a boolean"), "invalid_parameter_type"))
        }
    }
}

fn rerank(request: &HttpRequest, service: &RerankService) -> Result<HttpResponse, Rejection> {
    let root = json::parse(&request.body).map_err(|e| bad_request(e.message(), "parse_error"))?;
    if !root.is_object() {
        return Err(bad_request("request body must be a JSON object", "invalid_request_body"));
    }
    // As in llama.cpp, unknown members are ignored.

    if let Some(model) = optional(&root, "model") {
        if !model.is_string() {
            return Err(bad_request("'model' must be a string", "invalid_parameter_type"));
        }
        // An empty name selects the loaded model, as a missing one does.
        if !model.str().is_empty() && !service.serves_model(model.str()) {
            return Err(error(404, "requested rerank model is not loaded", "model_not_found"));
        }
    }

    // llama.cpp tells the TEI form by the presence of `texts`, whatever else
    // the body holds.
    let tei = root.contains("texts");

    let Some(query_value) = optional(&root, "query") else {
        return Err(bad_request("\"query\" must be provided", "missing_query"));
    };
    let query = input_of(query_value, "'query'")?;
    if query.content.iter().all(|part| part.value.is_empty()) {
        return Err(bad_request("'query' must not be empty", "empty_query"));
    }

    let documents_value = optional(&root, "documents").or_else(|| optional(&root, "texts"));
    let Some(documents_value) =
        documents_value.filter(|documents| documents.is_array() && !documents.is_empty())
    else {
        return Err(bad_request(
            "\"documents\" must be a non-empty array of strings or objects",
            "invalid_documents",
        ));
    };
    if documents_value.len() > MAX_DOCUMENTS {
        return Err(bad_request(
            &format!("a request takes at most {MAX_DOCUMENTS} documents"),
            "too_many_documents",
        ));
    }
    let documents = documents_value
        .items()
        .iter()
        .map(|item| input_of(item, "each document"))
        .collect::<Result<Vec<_>, _>>()?;

    let mut top_n = documents.len();
    if let Some(value) = optional(&root, "top_n") {
        let number = value.as_double(0.0);
        if !value.is_number() || number != number.floor() {
            return Err(bad_request("\"top_n\" must be an integer", "invalid_parameter_type"));
        }
        if number < 0.0 {
            return Err(bad_request("\"top_n\" must be >= 0", "invalid_top_n"));
        }
        top_n = top_n.min(value.as_size(documents.len()));
    }

    // `return_text` belongs to the TEI form only, as in llama.cpp.
    let return_text =
        if tei { optional_bool(&root, "return_text")?.unwrap_or(false) } else { false };
    // `return_documents` belongs to the Jina form, as in vLLM and Jina; off by
    // default, as llama-server returns no documents.
    let return_documents =
        if tei { false } else { optional_bool(&root, "return_documents")?.unwrap_or(false) };

    // Gufo's own members: the instruction of an instruction-following
    // reranker, and TEI's `truncate`.
    let mut options = RerankRequestOptions::default();
    if let Some(value) = optional(&root, "instruction") {
        if !value.is_string() {
            return Err(bad_request("'instruction' must be a string", "invalid_parameter_type"));
        }
        value.str().clone_into(&mut options.instruction);
    }
    if let Some(truncate) = optional_bool(&root, "truncate")? {
        options.truncate = truncate;
    }

    let mut scores = RerankScores::default();
    let mut message = String::new();
    let or = |message: &str, fallback: &str| {
        if message.is_empty() { fallback.to_owned() } else { message.to_owned() }
    };
    match service.rerank(
        &query,
        &documents,
        request.is_cancelled.clone(),
        &mut scores,
        &mut message,
        &options,
    ) {
        RerankStatus::Ok => {}
        RerankStatus::Cancelled => return Err(error(499, "rerank request cancelled", "cancelled")),
        RerankStatus::InputTooLong => {
            let message = if scores.failed_index < documents.len() {
                format!(
                    "document at index {} exceeds the model's context window",
                    scores.failed_index
                )
            } else {
                "a document exceeds the model's context window".to_owned()
            };
            return Err(bad_request(&message, "context_length_exceeded"));
        }
        RerankStatus::InvalidInput => {
            return Err(bad_request(&or(&message, "invalid rerank input"), "invalid_input"));
        }
        RerankStatus::UnsupportedInput => {
            return Err(bad_request(
                &or(&message, "unsupported rerank input"),
                "unsupported_input",
            ));
        }
        RerankStatus::Failed => {
            return Err(error(500, &or(&message, "rerank failed"), "rerank_failed"));
        }
        RerankStatus::DeviceLost => {
            return Err(error(503, "GPU device lost; restart the server", "device_lost"));
        }
    }

    let prompt_tokens: usize = scores.token_counts.iter().sum();

    // Highest score first; equal scores keep their input order.
    let mut order: Vec<usize> = (0..documents.len()).collect();
    order.sort_by(|&left, &right| {
        scores.scores[right].partial_cmp(&scores.scores[left]).unwrap_or(std::cmp::Ordering::Equal)
    });
    order.truncate(top_n);

    let mut body = if tei {
        String::from("[")
    } else {
        format!(
            r#"{{"model":{},"object":"list","usage":{{"prompt_tokens":{prompt_tokens},"total_tokens":{prompt_tokens}}},"results":["#,
            string_json(&service.model_id())
        )
    };
    for (rank, &index) in order.iter().enumerate() {
        if rank != 0 {
            body.push(',');
        }
        body.push_str(&format!(
            r#"{{"index":{index},"{}":{}"#,
            if tei { "score" } else { "relevance_score" },
            format_f32(scores.scores[index])
        ));
        if tei && return_text {
            body.push_str(&format!(r#","text":{}"#, string_json(&text_of(&documents[index]))));
        }
        if return_documents {
            // A string comes back as `{"text": ...}`, as vLLM and Jina return
            // it; an object comes back as sent.
            let sent = &documents_value.items()[index];
            let document = if sent.is_string() {
                Value::object().with("text", sent.str())
            } else {
                sent.clone()
            };
            body.push_str(r#","document":"#);
            body.push_str(&document.dump().unwrap_or_default());
        }
        body.push('}');
    }
    body.push_str(if tei { "]" } else { "]}" });

    let mut response = HttpResponse::new(200, "OK", body)
        .with_header("Content-Type", "application/json")
        .with_header("X-Gufo-Schema", RERANK_API_SCHEMA)
        .with_header("X-Gufo-Rerank-Backend", service.backend_name());
    response.log_details = format!(
        "model={} documents={} results={} prompt_tokens={prompt_tokens}{}",
        service.model_id(),
        documents.len(),
        order.len(),
        if tei { " shape=tei" } else { " shape=jina" }
    );
    Ok(response)
}

/// `IsRerankApiPath`.
pub fn is_rerank_api_path(path: &str) -> bool {
    matches!(
        path,
        RERANK_PATH
            | RERANKING_PATH
            | NATIVE_RERANK_PATH
            | NATIVE_RERANKING_PATH
            | COHERE_V2_RERANK_PATH
    )
}

/// `POST` on the rerank routes; other methods answer 405
/// (`HandleRerankApiRequest`).
pub fn handle_rerank_api_request(request: &HttpRequest, service: &RerankService) -> HttpResponse {
    if is_rerank_api_path(&request.path) && request.method == "POST" {
        return rerank(request, service).unwrap_or_else(|response| *response);
    }
    *error(405, "HTTP method is not supported for this rerank endpoint", "method_not_allowed")
}
