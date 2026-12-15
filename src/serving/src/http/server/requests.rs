//! Reading the compatibility APIs' requests: messages and their content,
//! reasoning items and options, Anthropic turns, and the request body.

use super::*;

pub(super) fn text_of(result: &GenerationResult) -> String {
    Utf8Decoder::default().push(&result.text, true)
}

pub(super) fn not_implemented(
    _: &HttpRequest,
    _: &Arc<dyn TextGenerationBackend>,
) -> Result<HttpResponse> {
    Ok(err(
        501,
        "Not Implemented",
        "endpoint not implemented on this text model",
        "server_error",
        "not_implemented",
    ))
}

/// What a compatibility route accepts where llama.cpp and Gufo differ
/// (`--api-compat`), and where the Responses route puts the raw reasoning.
#[derive(Clone, Copy, Default)]
pub(super) struct Semantics {
    pub(super) compat: ApiCompat,
    pub(super) target: ResponsesReasoningTarget,
}

pub(super) fn invalid_compatibility_request(message: &str) -> HttpResponse {
    err(400, "Bad Request", message, "invalid_request_error", "invalid_request")
}

/// The served name a validated request selected (`RequestedModel`);
/// responses echo it. A request without one, or with an empty one, is
/// answered under the primary name.
pub(super) fn requested_model(body: &Value, backend: &Arc<dyn TextGenerationBackend>) -> String {
    match body.find("model") {
        Some(Value::String(model)) if !model.is_empty() => model.clone(),
        _ => backend.model_id(),
    }
}

/// Per-endpoint allowances for the shared compatibility validator
/// (`CompatibilityAllowances`). Every field left false rejects its request
/// field on that endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CompatibilityAllowances<'a> {
    /// Request field carrying stop sequences, empty when the endpoint has
    /// none.
    pub stop_field: &'a str,
    pub stream: bool,
    pub stream_options: bool,
    pub ignore_eos: bool,
    pub logprobs: bool,
    pub response_controls: bool,
    pub thinking: bool,
    pub output_config: bool,
    /// Messages tools and tool_choice; Responses uses `response_controls`.
    pub tools: bool,
}

/// `ReadCompatibilityOptions`: validates the text subset before dispatch so
/// a client never gets an answer to a different request; the output limit of
/// `token_field` and the sampling.
#[allow(clippy::result_large_err)]
pub(crate) fn read_compatibility_options(
    body: &Value,
    backend: &Arc<dyn TextGenerationBackend>,
    token_field: &str,
    thinking: Option<bool>,
    allowances: CompatibilityAllowances<'_>,
) -> std::result::Result<(usize, SamplingConfig), HttpResponse> {
    if !body.is_object() {
        return Err(invalid_compatibility_request("request body must be an object"));
    }
    if let Some(model) = body.find("model") {
        let Value::String(model) = model else {
            return Err(invalid_compatibility_request("'model' must be a string"));
        };
        // An empty name selects the primary model, as a missing one does.
        if !model.is_empty() && !backend.serves_model(model) {
            return Err(err(
                404,
                "Not Found",
                "requested model is not loaded",
                "invalid_request_error",
                "model_not_found",
            ));
        }
    }
    for field in ["stream", "echo", "store", "background"] {
        let Some(value) = body.find(field) else {
            continue;
        };
        // As on Chat Completions, an explicit null leaves the flag unset,
        // which these endpoints serve as false.
        if value.is_null() {
            continue;
        }
        if field == "stream" && allowances.stream {
            if !value.is_bool() {
                return Err(invalid_compatibility_request("'stream' must be a boolean"));
            }
            continue;
        }
        if !value.is_bool() || value.as_bool(false) {
            return Err(invalid_compatibility_request(&format!("'{field}' must be false")));
        }
    }
    for field in ["n", "best_of"] {
        if let Some(value) = body.find(field)
            && (!value.is_number() || value.as_double(0.0) != 1.0)
        {
            return Err(invalid_compatibility_request(&format!("only '{field}=1' is supported")));
        }
    }
    for field in [
        "stream_options",
        "ignore_eos",
        "stop",
        "stop_sequences",
        "logprobs",
        "top_logprobs",
        "suffix",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "output_config",
        "text",
        "reasoning",
        "reasoning_effort",
        "thinking",
        "chat_template_kwargs",
        "previous_response_id",
        "conversation",
        "include",
        "truncation",
        "modalities",
        "audio",
    ] {
        let allowed = field == allowances.stop_field
            || (field == "stream_options" && allowances.stream_options)
            || (field == "ignore_eos" && allowances.ignore_eos)
            || (field == "logprobs" && allowances.logprobs)
            || (field == "thinking" && allowances.thinking)
            || (field == "output_config" && allowances.output_config)
            || ((field == "tools" || field == "tool_choice") && allowances.tools)
            || (allowances.response_controls
                && matches!(
                    field,
                    "text"
                        | "reasoning"
                        | "tools"
                        | "tool_choice"
                        | "parallel_tool_calls"
                        | "include"
                        | "top_logprobs"
                ));
        if !allowed && body.contains(field) {
            return Err(invalid_compatibility_request(&format!(
                "request field '{field}' is not supported on this endpoint"
            )));
        }
    }
    for field in ["max_tokens", "max_completion_tokens", "max_output_tokens", "n_predict"] {
        if field != token_field && body.contains(field) {
            return Err(invalid_compatibility_request(&format!(
                "use '{token_field}' on this endpoint"
            )));
        }
    }
    let defaults = backend.sampling_defaults();
    let mut max_tokens = defaults.max_tokens;
    read_integer(body, token_field, 1, u64::from(u32::MAX), &mut max_tokens)
        .map_err(|e| invalid_compatibility_request(&e.message))?;
    let sampling = parse_sampling_config(body, &defaults.resolve(thinking))
        .map_err(|e| err(400, "Bad Request", &e.message, "invalid_request_error", &e.code))?;
    Ok((max_tokens, sampling))
}

/// `cache_prompt` of a raw completion: `false` skips the cache lookup for
/// this request; absent or null keeps the default, `true`.
#[allow(clippy::result_large_err)]
pub(super) fn read_cache_prompt(body: &Value) -> std::result::Result<bool, HttpResponse> {
    match body.find("cache_prompt") {
        None | Some(Value::Null) => Ok(true),
        Some(Value::Bool(cache_prompt)) => Ok(*cache_prompt),
        Some(_) => Err(invalid_compatibility_request("'cache_prompt' must be a boolean")),
    }
}

/// `cache_persist`: a boolean, default (and null) true.
#[allow(clippy::result_large_err)]
pub(super) fn read_cache_persist(body: &Value) -> std::result::Result<bool, HttpResponse> {
    match body.find("cache_persist") {
        None | Some(Value::Null) => Ok(true),
        Some(Value::Bool(cache_persist)) => Ok(*cache_persist),
        Some(_) => Err(invalid_compatibility_request("'cache_persist' must be a boolean")),
    }
}

/// `cache_capture`: a boolean, default (and null) true.
#[allow(clippy::result_large_err)]
pub(super) fn read_cache_capture(body: &Value) -> std::result::Result<bool, HttpResponse> {
    match body.find("cache_capture") {
        None | Some(Value::Null) => Ok(true),
        Some(Value::Bool(cache_capture)) => Ok(*cache_capture),
        Some(_) => Err(invalid_compatibility_request("'cache_capture' must be a boolean")),
    }
}

#[allow(clippy::result_large_err)]
pub(super) fn parse_body(request: &HttpRequest) -> std::result::Result<Value, HttpResponse> {
    json::parse(&request.body)
        .map_err(|e| err(400, "Bad Request", e.message(), "invalid_request_error", "parse_error"))
}

/// Maps `length_error` and `invalid_argument` of a compatibility route to
/// 400; other failures propagate to the connection.
pub(super) fn compatibility_errors(result: Result<HttpResponse>) -> Result<HttpResponse> {
    match result {
        Err(error) if error.kind() == TextErrorKind::Length => Ok(err(
            400,
            "Bad Request",
            error.message(),
            "invalid_request_error",
            "context_length_exceeded",
        )),
        Err(error) if error.kind() == TextErrorKind::InvalidArgument => {
            Ok(err(400, "Bad Request", error.message(), "invalid_request_error", "invalid_prompt"))
        }
        other => other,
    }
}
