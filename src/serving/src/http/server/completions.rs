//! The OpenAI completions and Responses routes and the Anthropic Messages
//! routes.

use super::*;
use crate::chat_request::{
    ChatApi, DecodeFailed, Decoded, DecodedChatRequest, adapt_compatibility_body, chat_environment,
    decode_chat_request, decode_lora_member,
};

pub(super) fn openai_completions(
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
) -> Result<HttpResponse> {
    compatibility_errors((|| {
        let body = try_response!(parse_body(request));
        let (max_tokens, mut sampling) = try_response!(read_compatibility_options(
            &body,
            backend,
            "max_tokens",
            backend.reasoning_defaults().enabled,
            CompatibilityAllowances {
                stop_field: "stop",
                stream: true,
                stream_options: true,
                ignore_eos: true,
                logprobs: true,
                ..CompatibilityAllowances::default()
            },
        ));
        if let Err(error) = parse_logprobs(&body, false, &mut sampling) {
            return Ok(invalid_compatibility_request(&error.message));
        }
        let stream = body.find("stream").is_some_and(|s| s.as_bool(false));
        let mut include_usage = false;
        if let Some(options) = body.find("stream_options") {
            if !stream || !options.is_object() {
                return Ok(invalid_compatibility_request(
                    "'stream_options' requires streaming and must be an object",
                ));
            }
            for (key, value) in options.members() {
                let Value::Bool(value) = value else {
                    return Ok(invalid_compatibility_request(
                        "only boolean 'stream_options.include_usage' is supported",
                    ));
                };
                if key != "include_usage" {
                    return Ok(invalid_compatibility_request(
                        "only boolean 'stream_options.include_usage' is supported",
                    ));
                }
                include_usage = *value;
            }
        }
        let ignore_eos = match body.find("ignore_eos") {
            None => false,
            Some(Value::Bool(value)) => *value,
            Some(_) => {
                return Ok(invalid_compatibility_request("'ignore_eos' must be a boolean"));
            }
        };
        let return_progress = match body.find("return_progress") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(value)) => *value,
            Some(_) => {
                return Ok(invalid_compatibility_request("'return_progress' must be a boolean"));
            }
        };
        let stop_sequences =
            match parse_stop_sequences(body.find("stop"), StopSequenceFormat::OpenAi) {
                Ok(sequences) => sequences,
                Err(message) => return Ok(invalid_compatibility_request(&message)),
            };
        let cache_prompt = try_response!(read_cache_prompt(&body));
        let cache_persist = try_response!(read_cache_persist(&body));
        let cache_capture = try_response!(read_cache_capture(&body));
        let Some(Value::String(prompt)) = body.find("prompt") else {
            return Ok(invalid_compatibility_request("'prompt' must be a single string"));
        };
        if prompt.is_empty() {
            return Ok(err(
                400,
                "Bad Request",
                "'prompt' is required",
                "invalid_request_error",
                "missing_prompt",
            ));
        }
        let lora = match decode_lora_member(&body, backend.lora_count())
            .map_err(|failure| Error::new(TextErrorKind::Logic, failure.to_string()))?
        {
            Ok(lora) => lora,
            Err(rejection) => return Ok(rejection),
        };
        let mut generation = start_complete(
            backend,
            prompt,
            max_tokens,
            &sampling,
            request.is_cancelled.clone(),
            stream,
            ignore_eos,
            &request.client_id,
            &stop_sequences,
            return_progress,
            cache_prompt,
            cache_persist,
            cache_capture,
            &lora,
        )?;
        let id = random_id("cmpl-", 12);
        let created = unix_time();
        let model = requested_model(&body, backend);
        if stream {
            return Ok(streaming_completion(
                generation,
                id,
                created,
                model,
                include_usage,
                return_progress,
                cache_persist,
                sampling.logprobs,
            ));
        }
        let result = generation.wait(None)?;
        let choice = Value::object()
            .with("text", text_of(&result))
            .with("index", 0)
            .with(
                "logprobs",
                if sampling.logprobs.is_some() {
                    completion_logprobs(&result.logprobs, 0)
                } else {
                    Value::Null
                },
            )
            .with(
                "finish_reason",
                if result.finish_reason == FinishReason::Length { "length" } else { "stop" },
            );
        let response = Value::object()
            .with("id", id)
            .with("object", "text_completion")
            .with("created", created)
            .with("model", model)
            .with("choices", vec![choice])
            .with("usage", usage_json(&result))
            .with("timings", generation_timings(&result))
            .with("cache_persist", cache_persist);
        Ok(with_timing(ok(&response), &result))
    })())
}

/// Raw Completions over SSE: empty-text `prompt_progress` chunks when asked,
/// one `text_completion` chunk per piece (with its token's log
/// probabilities when `logprobs` asks for them), a terminal chunk with the
/// finish reason, optionally a usage chunk, then `[DONE]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn streaming_completion(
    mut generation: Box<dyn GenerationRequest>,
    id: String,
    created: u64,
    model: String,
    include_usage: bool,
    return_progress: bool,
    cache_persist: bool,
    logprobs: Option<u32>,
) -> HttpResponse {
    let stream_log = Arc::new(Mutex::new(StreamLog::default()));
    let log = stream_log.clone();
    let body: crate::http::StreamingBody = Box::new(move |writer| {
        let pending_logprobs = std::cell::RefCell::new(None::<Value>);
        let mut text_offset = 0usize;
        let chunk = |text: &str, finish_reason: Option<&str>, usage: Option<Value>| {
            let base = Value::object()
                .with("id", id.as_str())
                .with("object", "text_completion")
                .with("created", created)
                .with("model", model.as_str());
            match usage {
                Some(usage) => base.with("choices", Vec::<Value>::new()).with("usage", usage),
                None => base.with(
                    "choices",
                    vec![
                        Value::object()
                            .with("text", text)
                            .with("index", 0)
                            .with(
                                "logprobs",
                                pending_logprobs.borrow_mut().take().unwrap_or_default(),
                            )
                            .with("finish_reason", finish_reason.map_or(Value::Null, Value::from)),
                    ],
                ),
            }
        };
        let mut decoder = Utf8Decoder::default();
        let connected = std::cell::Cell::new(true);
        // Any write commits the deferred headers; after that, failures are
        // SSE errors.
        let started = std::cell::Cell::new(return_progress);
        let writer = std::cell::RefCell::new(writer);
        let write = |bytes: &[u8]| {
            started.set(true);
            let sent = connected.get() && (writer.borrow_mut())(bytes);
            connected.set(sent);
            sent
        };
        let mut on_progress = |progress: &PromptProgress| {
            write(&sse(
                &chunk("", None, None).with("prompt_progress", prompt_progress_json(progress))
            ))
        };
        // Admitted or long queued: commit the headers.
        let mut on_start = || write(b"");
        let outcome = generation.wait_streaming(StreamCallbacks {
            on_token: Some(&mut |piece| {
                if logprobs.is_some()
                    && let Some(values) = piece.logprobs
                {
                    *pending_logprobs.borrow_mut() =
                        Some(completion_logprobs(std::slice::from_ref(values), text_offset));
                }
                let text = decoder.push(piece, false);
                text_offset += unicode_length(text.as_bytes());
                write(&sse(&chunk(&text, None, None)))
            }),
            on_progress: if return_progress { Some(&mut on_progress) } else { None },
            on_start: Some(&mut on_start),
        });
        let connected = connected.get();
        let writer = writer.into_inner();
        let result = match outcome {
            Ok(result) => result,
            Err(failure) if !started.get() => return Err(failure),
            Err(failure) => {
                let (message, code) = crate::openai_chat::stream_failure(&failure);
                let event = Value::object().with(
                    "error",
                    Value::object()
                        .with("message", message)
                        .with("type", "server_error")
                        .with("code", code),
                );
                let sent = writer(&sse(&event));
                if let Ok(mut log) = log.lock() {
                    log.error_code = code.to_owned();
                    log.error_event_sent = sent;
                }
                writer(b"data: [DONE]\n\n");
                return Ok(());
            }
        };
        if let Ok(mut log) = log.lock() {
            log.details = generation_log_details(&result);
        }
        record_server_metrics(&result);
        if !connected || result.cancelled {
            return Ok(());
        }
        let finish = if result.finish_reason == FinishReason::Length { "length" } else { "stop" };
        // llama.cpp reports timings on the terminal chunk regardless of the
        // optional usage chunk.
        // The finishing and usage chunks echo the applied `cache_persist`.
        let terminal = chunk(&decoder.push(&[], true), Some(finish), None)
            .with("timings", generation_timings(&result))
            .with("cache_persist", cache_persist);
        if !writer(&sse(&terminal)) {
            return Ok(());
        }
        if include_usage
            && !writer(&sse(
                &chunk("", None, Some(usage_json(&result))).with("cache_persist", cache_persist)
            ))
        {
            return Ok(());
        }
        writer(b"data: [DONE]\n\n");
        Ok(())
    });
    let mut response = HttpResponse::new(200, "OK", Vec::new())
        .with_header("Content-Type", "text/event-stream")
        .with_header("Cache-Control", "no-cache")
        .with_header("X-Accel-Buffering", "no");
    response.streaming_body = Some(body);
    response.defer_stream_headers = !return_progress;
    response.stream_log = Some(stream_log);
    response
}

/// `DecodeCompatibilityChat`: a Responses or Messages body decoded by
/// gufo-chat-request from the server's reasoning defaults, with
/// `read_compatibility_options` at the point each API checks it, after
/// rusty-gufo's `--api-compat` and `--responses-reasoning-target` adapted the
/// body. The error is the response.
#[allow(clippy::result_large_err)]
fn decode_compatibility_chat(
    api: ChatApi,
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
    semantics: Semantics,
) -> Result<std::result::Result<DecodedChatRequest, HttpResponse>> {
    let body =
        match adapt_compatibility_body(api, &request.body, semantics.compat, semantics.target) {
            Ok(body) => body,
            Err(response) => return Ok(Err(response)),
        };
    let mut environment = chat_environment(backend);
    environment.image_budget_bytes = request.image_budget_bytes;
    environment.compatibility = Some(Box::new(|api, body: &Value, thinking| {
        if api == ChatApi::Responses {
            return read_compatibility_options(
                body,
                backend,
                "max_output_tokens",
                thinking,
                CompatibilityAllowances {
                    stream: true,
                    response_controls: true,
                    ..CompatibilityAllowances::default()
                },
            );
        }
        read_compatibility_options(
            body,
            backend,
            "max_tokens",
            thinking,
            CompatibilityAllowances {
                stop_field: "stop_sequences",
                stream: true,
                thinking: true,
                output_config: true,
                tools: true,
                ..CompatibilityAllowances::default()
            },
        )
    }));
    match decode_chat_request(api, &body, &environment) {
        Ok(Decoded::Accepted(decoded)) => Ok(Ok(decoded)),
        Ok(Decoded::Rejected(response)) => Ok(Err(response)),
        Err(DecodeFailed) => Err(Error::new(TextErrorKind::Logic, DecodeFailed.to_string())),
    }
}

pub(super) fn openai_responses(
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
    semantics: Semantics,
) -> Result<HttpResponse> {
    compatibility_errors((|| {
        let mut decoded = try_response!(decode_compatibility_chat(
            ChatApi::Responses,
            request,
            backend,
            semantics
        )?);
        decoded.chat.client_id = request.client_id.clone();
        crate::openai_chat::create_openai_response(
            request,
            backend,
            &decoded.chat,
            decoded.max_tokens.unwrap_or(0),
            &decoded.sampling,
            decoded.stream,
            semantics.target,
            &decoded.model.unwrap_or_else(|| backend.model_id()),
        )
    })())
}

/// `POST /v1/responses/input_tokens` (`OpenAiResponsesInputTokens`): the
/// prompt size of the same Responses request, without scheduling generation.
pub(super) fn openai_responses_input_tokens(
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
    semantics: Semantics,
) -> Result<HttpResponse> {
    compatibility_errors((|| {
        let mut decoded = try_response!(decode_compatibility_chat(
            ChatApi::Responses,
            request,
            backend,
            semantics
        )?);
        decoded.chat.client_id = request.client_id.clone();
        count_openai_input_tokens(&decoded.chat, backend)
    })())
}

pub(super) fn anthropic_messages(
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
    semantics: Semantics,
) -> Result<HttpResponse> {
    compatibility_errors(anthropic_too_long((|| {
        let mut decoded = try_response!(decode_compatibility_chat(
            ChatApi::Messages,
            request,
            backend,
            semantics
        )?);
        decoded.chat.client_id = request.client_id.clone();
        crate::openai_chat::create_anthropic_message(
            request,
            backend,
            &decoded.chat,
            decoded.max_tokens.unwrap_or(0),
            &decoded.sampling,
            decoded.stream,
            &decoded.model.unwrap_or_else(|| backend.model_id()),
        )
    })()))
}

/// A prompt that does not fit the context in Anthropic's wording, which
/// Claude Code answers by compacting the conversation instead of failing
/// the turn.
fn anthropic_too_long(result: Result<HttpResponse>) -> Result<HttpResponse> {
    let Err(error) = &result else {
        return result;
    };
    let Some(too_long) = error.too_long() else {
        return result;
    };
    let message =
        format!("prompt is too long: {} tokens > {} maximum", too_long.tokens, too_long.maximum);
    Ok(err(400, "Bad Request", &message, "invalid_request_error", "context_length_exceeded"))
}

/// `POST /v1/messages/count_tokens` (`AnthropicCountTokens`): the prompt size
/// a Messages request would have, cached tokens included, without generating
/// or touching the conversation cache.
pub(super) fn anthropic_count_tokens(
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
    semantics: Semantics,
) -> Result<HttpResponse> {
    compatibility_errors((|| {
        let decoded = try_response!(decode_compatibility_chat(
            ChatApi::Messages,
            request,
            backend,
            semantics
        )?);
        if decoded.stream {
            return Ok(invalid_compatibility_request("'stream' must be false"));
        }
        match backend.count_chat_tokens(&decoded.chat)? {
            Some(tokens) => Ok(ok(&Value::object().with("input_tokens", tokens))),
            None => not_implemented(request, backend),
        }
    })())
}
