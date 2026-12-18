//! The supported OpenAI Chat Completions subset and the Responses and
//! Messages outputs (Gufo 0.39.0's `src/serving/api/openai_chat.cpp`).
//! Request bodies decode in gufo-chat-request (`crate::chat_request`),
//! generated text parses in gufo-generation-parse
//! (`crate::generation_parse`), and the JSON and SSE encoders are
//! gufo-chat-response's. Streamed responses consume scheduler-published
//! pieces inside `HttpResponse::streaming_body`; socket writes never own or
//! execute model state.

use std::cell::{Cell, RefCell};
use std::sync::{Arc, Mutex};

use gufo_chat_response::chat::{ChatStream, NonStreamingInput, ToolCall, stream_error_sse};
use gufo_chat_response::format::{
    error_response_json, input_tokens_json, rendered_prompt_json, text_generation_error_json,
};
use gufo_chat_response::{FinishReason as ChatFinish, Metrics, ToolDelta};
use gufo_core::json::Value;
use gufo_core::sampling::SamplingConfig;
use gufo_core::text::{ChatRequest, Error, ErrorKind, InitialOutputState, Result, ToolChoice};
use gufo_generation_parse::Event;

use crate::backend::{
    FinishReason, GenerationRequest, GenerationResult, PromptProgress, ReasoningMarkup,
    StreamCallbacks, TextGenerationBackend, TokenPiece, start_chat,
};
use crate::component_text_cache::component_cache_json;
use crate::generation_metrics::{
    generation_log_details, generation_timings, prefill_tokens_per_second, prompt_progress_json,
    server_timing,
};
use crate::generation_parse::{
    GenerationMarkup, GenerationSetup, GenerationStream, dialect_generation_markup,
    parse_generated_text, parse_setup, select_generation_markup, source_spans, text,
};
use crate::http::{BodyWriter, HttpRequest, HttpResponse, StreamLog};
use crate::logging;
use crate::logprobs::{ResponsesLogprobs, chat_logprobs, responses_stream_logprobs};
use crate::metrics::record_server_metrics;
use crate::util::{random_id, unix_time};

mod anthropic;
mod request;
mod responses;

use anthropic::AnthropicOutput;
pub use request::*;
use responses::ResponsesOutput;

struct ParsedChatRequest {
    chat: ChatRequest,
    model: String,
    max_tokens: usize,
    sampling: SamplingConfig,
    stream: bool,
    include_usage: bool,
}

/// One SSE `data:` frame of `value`.
pub(crate) fn sse(value: &Value) -> Vec<u8> {
    format!("data: {}\n\n", value.dump().unwrap_or_default()).into_bytes()
}

/// Whether `c` is ASCII whitespace (`std::isspace` in the C locale).
fn is_space(c: char) -> bool {
    c.is_ascii_whitespace() || c == '\u{b}'
}

/// Seconds since the epoch, as the encoders take them (`Now`).
fn created() -> i64 {
    i64::try_from(unix_time()).unwrap_or(i64::MAX)
}

/// The request errors of this API (`Error`), always
/// `invalid_request_error`.
fn error(status: u16, reason: &str, message: &str, code: &str) -> HttpResponse {
    HttpResponse::new(
        status,
        reason,
        error_response_json(message, "invalid_request_error", code).into_bytes(),
    )
}

fn status_reason(status: u16) -> &'static str {
    match status {
        408 => "Request Timeout",
        429 => "Too Many Requests",
        503 => "Service Unavailable",
        502 => "Bad Gateway",
        507 => "Insufficient Storage",
        _ => "Internal Server Error",
    }
}

/// A generation failure as its HTTP response (`TextGenerationErrorResponse`):
/// its status, stable code and, for a memory refusal, the bytes.
pub(crate) fn text_generation_error_response(failure: &Error) -> Option<HttpResponse> {
    let code = failure.generation_code()?;
    let bytes =
        |value: Option<u64>| value.map(|value| usize::try_from(value).unwrap_or(usize::MAX));
    let body = text_generation_error_json(
        failure.message(),
        code.stable_code(),
        bytes(failure.required_bytes()),
        bytes(failure.remaining_bytes()),
    );
    let status = code.http_status();
    let mut response = HttpResponse::new(status, status_reason(status), body.into_bytes());
    if code.retryable() {
        response = response.with_header("Retry-After", "1");
    }
    Some(response)
}

/// The response to a failure before generation output: generation errors
/// by their code, prompt errors as 400; others propagate to the connection.
fn failure_response(failure: Error) -> Result<HttpResponse> {
    if let Some(response) = text_generation_error_response(&failure) {
        return Ok(response);
    }
    match failure.kind() {
        ErrorKind::InvalidArgument => {
            Ok(error(400, "Bad Request", failure.message(), "invalid_prompt"))
        }
        ErrorKind::Length => {
            Ok(error(400, "Bad Request", failure.message(), "context_length_exceeded"))
        }
        _ => Err(failure),
    }
}

/// The message and stable code of a failure in a stream that already sent
/// its head: the failure's own message, which the log keeps too, beside the
/// client's stable code.
pub(crate) fn stream_failure(failure: &Error) -> (String, &'static str) {
    let code = failure.generation_code().map_or("generation_failed", |code| code.stable_code());
    if failure.generation_code().is_none() {
        logging::error("chat", failure.message());
    }
    let message = if failure.message().is_empty() {
        "generation failed".to_owned()
    } else {
        failure.message().to_owned()
    };
    (message, code)
}

/// The markup of the dialect `generation` was admitted with: the runner's
/// own when it has one, else the built-in one of its format
/// (`RequestMarkup`, `SelectGenerationMarkup(ToolDialectId())`).
fn request_markup(generation: &dyn GenerationRequest) -> GenerationMarkup {
    let dialect = generation.tool_dialect().map_or_else(
        || select_generation_markup(generation.tool_format()),
        dialect_generation_markup,
    );
    GenerationMarkup { qwen_verbatim_values: generation.qwen_verbatim_values(), ..dialect }
}

/// The encoders' finish reason (`CFinishReason`).
fn finish_reason(reason: FinishReason) -> ChatFinish {
    match reason {
        FinishReason::Length => ChatFinish::Length,
        FinishReason::StopSequence => ChatFinish::StopSequence,
        // A cancelled result reaches no encoder.
        FinishReason::Stop | FinishReason::Cancelled => ChatFinish::Stop,
    }
}

/// The metrics the encoders report (`MetricsHolder`).
fn metrics(result: &GenerationResult) -> Metrics {
    Metrics {
        prompt_tokens: result.prompt_tokens,
        completion_tokens: result.completion_tokens,
        cached_prompt_tokens: result.cached_prompt_tokens,
        reasoning_tokens: result.reasoning_tokens,
        draft_tokens: result.draft_tokens,
        draft_accepted_tokens: result.draft_accepted_tokens,
        draft_rounds: result.draft_rounds,
        prompt_tokens_per_second: prefill_tokens_per_second(result),
        decode_ms: result.decode_ms,
        cache_hit: result.cache_hit,
        cache_miss_reason: result.cache_miss_reason.clone(),
        cache_common_prefix_tokens: result.cache_common_prefix_tokens,
        cache_checkpoint_tokens: result.cache_checkpoint_tokens,
        cache_restore_bytes: result.cache_restore_bytes,
        cache_snapshot_bytes: result.cache_snapshot_bytes,
        cache_disk_queued_bytes: result.cache_disk_queued_bytes,
        cache_restore_ms: result.cache_restore_ms,
        cache_snapshot_ms: result.cache_snapshot_ms,
        cache_disk_enqueue_ms: result.cache_disk_enqueue_ms,
        cache_disk_hit: result.cache_disk_hit,
        prefill_tokens: result.prefill_tokens,
        prefill_chunks: result.prefill_chunks,
        active_decode_prefill_chunks: result.active_decode_prefill_chunks,
        max_prefill_chunk_tokens: result.max_prefill_chunk_tokens,
        max_prefill_layer_groups: result.max_prefill_layer_groups,
        prefill_yield_rounds: result.prefill_yield_rounds,
        queue_depth_at_submit: result.queue_depth_at_submit,
        client_queue_depth_at_submit: result.client_queue_depth_at_submit,
        resident_requests_at_admission: result.resident_requests_at_admission,
        requested_logical_concurrency: result.requested_logical_concurrency,
        physical_execution_width: result.physical_execution_width,
        queue_ms: result.queue_ms,
        shared_prefix_wait_ms: result.shared_prefix_wait_ms,
        prefill_ms: result.prefill_ms,
        ttft_ms: result.ttft_ms,
        mean_inter_token_ms: result.mean_inter_token_ms,
        max_inter_token_ms: result.max_inter_token_ms,
        execution_plan: result.execution_plan.clone(),
        component_cache_json: result
            .component_cache
            .as_ref()
            .map(|component| component_cache_json(component).dump().unwrap_or_default())
            .unwrap_or_default(),
        timings_json: generation_timings(result).dump().unwrap_or_default(),
    }
}

/// An encoder's frame writer: false once the client is gone.
type Write<'a> = dyn FnMut(&str) -> bool + 'a;

/// The output of a chat compatibility API (`ResponsesOutput`,
/// `AnthropicOutput`): one document when buffered, its SSE events when
/// streamed. Both pass the Chat reasoning, UTF-8 and tool filters, so the
/// two transports carry the same items.
trait CompatibilityOutput {
    /// The events that commit the deferred headers.
    fn begin(&mut self, write: &mut Write<'_>) -> bool;
    /// Prompt progress before the first output.
    fn progress(&mut self, progress: &PromptProgress, write: &mut Write<'_>) -> bool;
    /// A reasoning or content delta; content with the log probabilities of
    /// its tokens, for outputs that report them.
    fn append(
        &mut self,
        text: &str,
        reasoning: bool,
        logprobs: Option<Value>,
        write: &mut Write<'_>,
    ) -> bool;
    fn tool(&mut self, call: &ToolDelta<'_>, write: &mut Write<'_>) -> Result<bool>;
    /// Closes the open items and returns the final document.
    fn complete(&mut self, result: &GenerationResult, write: &mut Write<'_>) -> String;
    fn fail(&mut self, message: &str, write: &mut Write<'_>) -> bool;
}

/// Which compatibility output a request gets.
#[derive(Debug, Clone, Copy)]
enum OutputKind {
    Responses(ResponsesReasoningTarget),
    Anthropic,
}

impl OutputKind {
    fn make(
        self,
        model: &str,
        chat: &ChatRequest,
        top_logprobs: Option<u32>,
        streaming: bool,
    ) -> Box<dyn CompatibilityOutput> {
        match self {
            Self::Responses(target) => {
                Box::new(ResponsesOutput::new(model, chat, top_logprobs, streaming, target))
            }
            Self::Anthropic => Box::new(AnthropicOutput::new(model, streaming)),
        }
    }
}

/// The request semantics of the compatibility routes where llama.cpp and
/// Gufo differ (`--api-compat`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ApiCompat {
    /// Gufo's: Messages thinking without `budget_tokens` has no budget, a
    /// Responses `reasoning` item restores only reasoning the server emits
    /// (encrypted reasoning is refused), and unknown Responses `reasoning`
    /// members are refused.
    #[default]
    Gufo,
    /// llama.cpp's: enabled Messages thinking defaults to a 10000-token
    /// budget, a Responses `reasoning` item without readable text is
    /// ignored, and the `reasoning` object takes only known members with
    /// checked values while unknown ones pass.
    LlamaCpp,
}

impl ApiCompat {
    /// The option value: `gufo` or `llama.cpp`.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "gufo" => Some(Self::Gufo),
            "llama.cpp" => Some(Self::LlamaCpp),
            _ => None,
        }
    }
}

/// Where a Responses `reasoning` item carries the model's raw reasoning
/// (`--responses-reasoning-target`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResponsesReasoningTarget {
    /// Upstream gufo's: one `summary_text` part in `summary` and the
    /// `response.reasoning_summary_*` events.
    #[default]
    Summary,
    /// OpenAI's and llama.cpp's: one `reasoning_text` part in `content` and
    /// the `response.reasoning_text.*` events.
    ReasoningText,
    /// Open Responses': the `reasoning_text` part in `content` and the
    /// `response.reasoning.*` events.
    Reasoning,
}

impl ResponsesReasoningTarget {
    /// The option value: `summary`, `reasoning-text` or `reasoning`.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "summary" => Some(Self::Summary),
            "reasoning-text" => Some(Self::ReasoningText),
            "reasoning" => Some(Self::Reasoning),
            _ => None,
        }
    }

    /// The streamed text's event: `delta` or `done`.
    fn text_event(self, kind: &str) -> String {
        match self {
            Self::Summary => format!("response.reasoning_summary_text.{kind}"),
            Self::ReasoningText => format!("response.reasoning_text.{kind}"),
            Self::Reasoning => format!("response.reasoning.{kind}"),
        }
    }
}

/// What one compatibility generation produced: the final document, empty
/// when the client left or a started stream failed, and the result.
struct Run {
    body: String,
    result: Option<GenerationResult>,
}

/// Runs one Responses or Messages generation (`CreateCompatibilityResponse`'s
/// body) through the Chat reasoning, UTF-8 and tool filters, buffered or as
/// the SSE events of `kind`'s output on `writer`. A Responses request with
/// `count` log probabilities joins them to its content by source position,
/// from the pieces even of a buffered response.
#[allow(clippy::too_many_arguments)]
fn run_compatibility(
    generation: &mut dyn GenerationRequest,
    chat: &ChatRequest,
    initial: InitialOutputState,
    reasoning: ReasoningMarkup,
    markup: GenerationMarkup,
    kind: OutputKind,
    model: &str,
    count: Option<u32>,
    writer: Option<&mut BodyWriter<'_>>,
    stream_log: &Mutex<StreamLog>,
) -> Result<Run> {
    let streaming = writer.is_some();
    let observe = count.is_some();
    let writer = RefCell::new(writer);
    let write = |frame: &str| match writer.borrow_mut().as_mut() {
        Some(writer) => writer(frame.as_bytes()),
        None => true,
    };
    let output = RefCell::new(kind.make(model, chat, count, streaming));
    let probabilities = RefCell::new(count.map(ResponsesLogprobs::new));
    let started = Cell::new(false);
    let connected = Cell::new(true);
    // A failure inside an event callback, raised once the parser returns.
    let failure = RefCell::new(None::<Error>);
    let mut run = Run { body: String::new(), result: None };
    // The lifecycle events commit the deferred headers, once the request
    // starts or produces anything; failures before them are HTTP errors.
    let begin = || {
        if started.replace(true) {
            return true;
        }
        let begun = output.borrow_mut().begin(&mut |frame| write(frame));
        connected.set(connected.get() && begun);
        begun
    };
    if streaming && chat.return_progress && !begin() {
        generation.cancel();
        return Ok(run);
    }
    // A buffered response reads the whole text at the end, so only the
    // final parse produces its calls.
    let setup = GenerationSetup {
        track_spans: observe,
        buffered: !streaming && !observe,
        ..parse_setup(chat, initial, reasoning, generation.reasoning_repeats(), markup)
    };
    let parser = RefCell::new(GenerationStream::new(&setup)?);
    let on_event = |event: Event<'_>| {
        let sent = match event {
            Event::ReasoningDelta { text: delta, .. } => {
                output.borrow_mut().append(&text(delta), true, None, &mut |frame| write(frame))
            }
            Event::ContentDelta { text: delta, spans } => {
                let logprobs = probabilities
                    .borrow_mut()
                    .as_mut()
                    .map(|probabilities| probabilities.take(&source_spans(spans)));
                output.borrow_mut().append(&text(delta), false, logprobs, &mut |frame| write(frame))
            }
            Event::ToolDelta { index, name, arguments, begin, complete } => {
                let id = if begin { random_id("call_", 20) } else { String::new() };
                let (name, arguments) = (text(name), text(arguments));
                let call = ToolDelta {
                    index,
                    begin,
                    id: &id,
                    name: &name,
                    arguments: &arguments,
                    complete,
                };
                match output.borrow_mut().tool(&call, &mut |frame| write(frame)) {
                    Ok(sent) => sent,
                    Err(error) => {
                        *failure.borrow_mut() = Some(error);
                        false
                    }
                }
            }
            _ => true,
        };
        connected.set(connected.get() && sent);
        sent
    };
    let feed = |bytes: &[u8]| -> Result<bool> {
        let fed = parser.borrow_mut().feed(bytes, &mut |event| on_event(event));
        match failure.borrow_mut().take() {
            Some(error) => Err(error),
            None => fed,
        }
    };
    let outcome = (|| -> Result<()> {
        let result = if streaming || observe {
            let mut on_token = |piece: &TokenPiece<'_>| {
                if let Some(probabilities) = probabilities.borrow_mut().as_mut() {
                    probabilities.push(piece, false);
                }
                if !begin() {
                    return false;
                }
                match feed(piece.text) {
                    Ok(fed) => fed,
                    Err(error) => {
                        *failure.borrow_mut() = Some(error);
                        false
                    }
                }
            };
            if streaming {
                let mut on_progress = |progress: &PromptProgress| {
                    begin() && output.borrow_mut().progress(progress, &mut |frame| write(frame))
                };
                let mut on_start = || begin();
                generation.wait_streaming(StreamCallbacks {
                    on_token: Some(&mut on_token),
                    on_progress: if chat.return_progress { Some(&mut on_progress) } else { None },
                    on_start: Some(&mut on_start),
                })?
            } else {
                generation.wait(Some(&mut on_token))?
            }
        } else {
            generation.wait(None)?
        };
        if let Some(error) = failure.borrow_mut().take() {
            return Err(error);
        }
        if let Ok(mut log) = stream_log.lock() {
            log.details = generation_log_details(&result);
        }
        record_server_metrics(&result);
        let result = run.result.insert(result);
        if result.cancelled || !begin() {
            return Ok(());
        }
        if !streaming && !observe && !feed(&result.text)? {
            return Ok(());
        }
        if let Some(probabilities) = probabilities.borrow_mut().as_mut() {
            probabilities.push(&TokenPiece::new(&[]), true);
        }
        let interrupted = result.finish_reason != FinishReason::Stop;
        let finished =
            parser.borrow_mut().finish(!interrupted, interrupted, &mut |event| on_event(event));
        if let Some(error) = failure.borrow_mut().take() {
            return Err(error);
        }
        if !finished? {
            connected.set(false);
            return Ok(());
        }
        run.body = output.borrow_mut().complete(result, &mut |frame| write(frame));
        Ok(())
    })();
    if let Err(failure) = outcome {
        if !streaming || !started.get() {
            return Err(failure);
        }
        let (message, code) = stream_failure(&failure);
        let sent = output.borrow_mut().fail(&message, &mut |frame| write(frame));
        if let Ok(mut log) = stream_log.lock() {
            log.error_code = code.to_owned();
            log.error_event_sent = sent;
        }
        connected.set(false);
    }
    if !connected.get() {
        generation.cancel();
    }
    Ok(run)
}

/// One Responses or Messages generation once validated
/// (`CreateCompatibilityResponse`): buffered, or the SSE events of `kind`'s
/// output. `requested_model` is the served name to report; empty reports
/// the primary name.
#[allow(clippy::too_many_arguments)]
fn create_compatibility_response(
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
    chat: &ChatRequest,
    max_tokens: usize,
    sampling: &SamplingConfig,
    stream: bool,
    kind: OutputKind,
    requested_model: &str,
) -> Result<HttpResponse> {
    let initial = backend.initial_output_state(chat);
    let count = sampling.logprobs.filter(|_| matches!(kind, OutputKind::Responses(_)));
    let mut generation = start_chat(
        backend,
        chat,
        max_tokens,
        sampling,
        request.is_cancelled.clone(),
        stream || count.is_some(),
    )?;
    let markup = request_markup(generation.as_ref());
    let reasoning = generation.reasoning_markup();
    let model =
        if requested_model.is_empty() { backend.model_id() } else { requested_model.to_owned() };
    if !stream {
        let log = Mutex::new(StreamLog::default());
        let run = run_compatibility(
            &mut *generation,
            chat,
            initial,
            reasoning,
            markup,
            kind,
            &model,
            count,
            None,
            &log,
        )?;
        let mut response = HttpResponse::new(200, "OK", run.body.into_bytes());
        if let Some(result) = &run.result {
            response = response.with_header("Server-Timing", server_timing(result));
        }
        response.log_details = log.lock().map(|log| log.details.clone()).unwrap_or_default();
        return Ok(response);
    }
    let stream_log = Arc::new(Mutex::new(StreamLog::default()));
    let log = stream_log.clone();
    let chat = chat.clone();
    let return_progress = chat.return_progress;
    let body: crate::http::StreamingBody = Box::new(move |writer| {
        run_compatibility(
            &mut *generation,
            &chat,
            initial,
            reasoning,
            markup,
            kind,
            &model,
            count,
            Some(writer),
            &log,
        )
        .map(drop)
    });
    Ok(event_stream(body, return_progress, stream_log))
}

/// A `text/event-stream` response; without `return_progress` its head waits
/// for the first event.
fn event_stream(
    body: crate::http::StreamingBody,
    return_progress: bool,
    stream_log: Arc<Mutex<StreamLog>>,
) -> HttpResponse {
    let mut response = HttpResponse::new(200, "OK", Vec::new())
        .with_header("Content-Type", "text/event-stream")
        .with_header("Cache-Control", "no-cache")
        .with_header("X-Accel-Buffering", "no");
    response.streaming_body = Some(body);
    response.defer_stream_headers = !return_progress;
    response.stream_log = Some(stream_log);
    response
}

/// `POST /v1/responses` once validated: one response, or its semantic SSE
/// events (`CreateOpenAiResponse`), the reasoning where `target` puts it.
/// `model` is the served name to report; empty reports the primary name.
#[allow(clippy::too_many_arguments)]
pub fn create_openai_response(
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
    chat: &ChatRequest,
    max_tokens: usize,
    sampling: &SamplingConfig,
    stream: bool,
    target: ResponsesReasoningTarget,
    model: &str,
) -> Result<HttpResponse> {
    let kind = OutputKind::Responses(target);
    create_compatibility_response(request, backend, chat, max_tokens, sampling, stream, kind, model)
}

/// `POST /v1/messages` once validated: one message of content blocks, or
/// Anthropic's SSE events (`CreateAnthropicMessage`). `model` as for
/// [`create_openai_response`].
pub fn create_anthropic_message(
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
    chat: &ChatRequest,
    max_tokens: usize,
    sampling: &SamplingConfig,
    stream: bool,
    model: &str,
) -> Result<HttpResponse> {
    let kind = OutputKind::Anthropic;
    create_compatibility_response(request, backend, chat, max_tokens, sampling, stream, kind, model)
}

/// A buffered Chat Completion (`NonStreamingResponse`).
fn non_streaming_response(
    request: &ParsedChatRequest,
    mut generation: Box<dyn GenerationRequest>,
    initial: InitialOutputState,
) -> Result<HttpResponse> {
    let result = generation.wait(None)?;
    let setup = parse_setup(
        &request.chat,
        initial,
        generation.reasoning_markup(),
        generation.reasoning_repeats(),
        request_markup(generation.as_ref()),
    );
    let generated =
        parse_generated_text(&setup, &result.text, result.finish_reason == FinishReason::Stop)?;
    let id = random_id("chatcmpl-", 20);
    let calls: Vec<ToolCall> = generated
        .calls
        .into_iter()
        .map(|call| ToolCall {
            id: random_id("call_", 20),
            name: call.name,
            arguments: call.arguments,
        })
        .collect();
    let logprobs_json = request
        .sampling
        .logprobs
        .map(|count| chat_logprobs(&result.logprobs, count).dump().unwrap_or_default())
        .unwrap_or_default();
    let metrics = metrics(&result);
    let body = gufo_chat_response::chat::non_streaming_response(&NonStreamingInput {
        id: &id,
        created: created(),
        model: &request.model,
        reasoning: &generated.reasoning,
        text: &generated.text,
        calls: &calls,
        logprobs_json: &logprobs_json,
        finish_reason: finish_reason(result.finish_reason),
        cache_persist: request.chat.cache_persist,
        metrics: &metrics,
    });
    record_server_metrics(&result);
    let mut output = HttpResponse::new(200, "OK", body.into_bytes())
        .with_header("Server-Timing", server_timing(&result));
    output.log_details = generation_log_details(&result);
    Ok(output)
}

/// A streamed Chat Completion (`StreamingResponse`): the role chunk, the
/// text and tool-call deltas with their tokens' log probabilities, the
/// terminal chunk, the optional usage chunk and `[DONE]`.
fn streaming_response(
    request: ParsedChatRequest,
    mut generation: Box<dyn GenerationRequest>,
    initial: InitialOutputState,
) -> HttpResponse {
    let id = random_id("chatcmpl-", 20);
    let created = created();
    let markup = request_markup(generation.as_ref());
    let reasoning = generation.reasoning_markup();
    let repeats = generation.reasoning_repeats();
    let stream_log = Arc::new(Mutex::new(StreamLog::default()));
    let log = stream_log.clone();
    let return_progress = request.chat.return_progress;
    let body: crate::http::StreamingBody = Box::new(move |writer| {
        let chat = &request.chat;
        let writer = RefCell::new(writer);
        let write = |frame: &str| (writer.borrow_mut())(frame.as_bytes());
        let stream = RefCell::new(ChatStream::new(id, created, request.model.clone()));
        let connected = Cell::new(true);
        let started = Cell::new(false);
        // The log probabilities of the current token go with its first
        // delta, or with an empty one when its text is held back.
        let pending_logprobs = RefCell::new(String::new());
        let take_logprobs = || std::mem::take(&mut *pending_logprobs.borrow_mut());
        // The role chunk commits the deferred headers, once the request
        // starts or produces anything; failures before it are HTTP errors.
        let begin = || {
            if !started.replace(true) {
                connected.set(stream.borrow_mut().emit_role(&mut |frame| write(frame)));
            }
            connected.get()
        };
        if chat.return_progress && !begin() {
            generation.cancel();
            return Ok(());
        }
        let mut parser =
            GenerationStream::new(&parse_setup(chat, initial, reasoning, repeats, markup))?;
        let final_calls = Cell::new(0_usize);
        let failure = RefCell::new(None::<Error>);
        let on_event = |event: Event<'_>| match event {
            Event::ReasoningDelta { text: delta, .. } | Event::ContentDelta { text: delta, .. } => {
                if delta.is_empty() {
                    return true;
                }
                let reasoning = matches!(event, Event::ReasoningDelta { .. });
                let logprobs = take_logprobs();
                let sent = stream.borrow_mut().emit_text_delta(
                    reasoning,
                    &text(delta),
                    &logprobs,
                    &mut |frame| write(frame),
                );
                connected.set(sent);
                sent
            }
            Event::ToolDelta { index, name, arguments, begin, complete } => {
                // Completion without more arguments needs no Chat delta.
                if !begin && arguments.is_empty() {
                    return connected.get();
                }
                let id = if begin { random_id("call_", 20) } else { String::new() };
                let (name, arguments) = (text(name), text(arguments));
                let call = ToolDelta {
                    index,
                    begin,
                    id: &id,
                    name: &name,
                    arguments: &arguments,
                    complete,
                };
                let logprobs = take_logprobs();
                let sent = stream
                    .borrow_mut()
                    .emit_tool_delta(&call, &logprobs, &mut |frame| write(frame));
                connected.set(sent);
                sent
            }
            Event::FinalCall { .. } => {
                final_calls.set(final_calls.get() + 1);
                true
            }
            _ => true,
        };
        let outcome = (|| -> Result<()> {
            let mut on_token = |piece: &TokenPiece<'_>| {
                if let (Some(values), Some(count)) = (piece.logprobs, request.sampling.logprobs) {
                    *pending_logprobs.borrow_mut() =
                        chat_logprobs(std::slice::from_ref(values), count)
                            .dump()
                            .unwrap_or_default();
                }
                if !begin() {
                    return false;
                }
                match parser.feed(piece.text, &mut |event| on_event(event)) {
                    Ok(true) => {}
                    Ok(false) => return false,
                    Err(error) => {
                        *failure.borrow_mut() = Some(error);
                        return false;
                    }
                }
                if !pending_logprobs.borrow().is_empty() {
                    let logprobs = take_logprobs();
                    connected.set(
                        stream.borrow_mut().emit_empty_delta(&logprobs, &mut |frame| write(frame)),
                    );
                }
                connected.get()
            };
            let mut on_progress = |progress: &PromptProgress| {
                let progress = prompt_progress_json(progress).dump().unwrap_or_default();
                let sent = begin()
                    && stream.borrow_mut().emit_progress(&progress, &mut |frame| write(frame));
                connected.set(sent);
                sent
            };
            let mut on_start = || begin();
            let result = generation.wait_streaming(StreamCallbacks {
                on_token: Some(&mut on_token),
                on_progress: if return_progress { Some(&mut on_progress) } else { None },
                on_start: Some(&mut on_start),
            })?;
            if let Some(error) = failure.borrow_mut().take() {
                return Err(error);
            }
            if let Ok(mut log) = log.lock() {
                log.details = generation_log_details(&result);
            }
            record_server_metrics(&result);
            if !connected.get() || result.cancelled || !begin() {
                return Ok(());
            }
            let interrupted = result.finish_reason != FinishReason::Stop;
            if !parser.finish(!interrupted, interrupted, &mut |event| on_event(event))? {
                return Ok(());
            }
            stream.borrow_mut().finish(
                finish_reason(result.finish_reason),
                final_calls.get() > 0,
                request.include_usage,
                request.chat.cache_persist,
                &metrics(&result),
                &mut |frame| write(frame),
            );
            Ok(())
        })();
        if let Err(failure) = outcome {
            if !started.get() {
                return Err(failure);
            }
            let (message, code) = stream_failure(&failure);
            let sent = stream_error_sse(&message, code, &mut |frame| write(frame));
            if let Ok(mut log) = log.lock() {
                log.error_code = code.to_owned();
                log.error_event_sent = sent;
            }
        }
        Ok(())
    });
    event_stream(body, return_progress, stream_log)
}

/// A Chat Completions request before parsing: the backend's sampling
/// defaults.
fn unparsed_chat(backend: &Arc<dyn TextGenerationBackend>) -> ParsedChatRequest {
    let defaults = backend.sampling_defaults();
    ParsedChatRequest {
        chat: ChatRequest::default(),
        model: String::new(),
        max_tokens: defaults.max_tokens,
        sampling: defaults.sampling,
        stream: false,
        include_usage: false,
    }
}

pub fn handle_openai_chat(
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
) -> Result<HttpResponse> {
    let mut parsed = unparsed_chat(backend);
    if let Some(response) = parse_request(request, backend, &mut parsed)? {
        return Ok(response);
    }
    let initial = backend.initial_output_state(&parsed.chat);
    start_chat(
        backend,
        &parsed.chat,
        parsed.max_tokens,
        &parsed.sampling,
        request.is_cancelled.clone(),
        parsed.stream,
    )
    .and_then(move |generation| {
        if parsed.stream {
            Ok(streaming_response(parsed, generation, initial))
        } else {
            non_streaming_response(&parsed, generation, initial)
        }
    })
    .or_else(failure_response)
}

/// Counts the same prompt as Chat Completions without scheduling generation
/// (`HandleOpenAiChatInputTokens`). Streaming options are accepted, but the
/// result is always one JSON response.
pub fn handle_openai_chat_input_tokens(
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
) -> Result<HttpResponse> {
    let mut parsed = unparsed_chat(backend);
    if let Some(response) = parse_request(request, backend, &mut parsed)? {
        return Ok(response);
    }
    count_openai_input_tokens(&parsed.chat, backend)
}

/// The Chat and Responses input-token count (`CountOpenAiInputTokens`),
/// including the unsupported-backend and prompt errors.
pub fn count_openai_input_tokens(
    chat: &ChatRequest,
    backend: &Arc<dyn TextGenerationBackend>,
) -> Result<HttpResponse> {
    match backend.count_chat_tokens(chat) {
        Ok(Some(tokens)) => {
            Ok(HttpResponse::new(200, "OK", input_tokens_json(tokens).into_bytes()))
        }
        Ok(None) => Ok(not_implemented_on_this_model()),
        Err(failure) => failure_response(failure),
    }
}

/// The 501 of an endpoint the loaded text model does not implement.
fn not_implemented_on_this_model() -> HttpResponse {
    let body = error_response_json(
        "endpoint not implemented on this text model",
        "server_error",
        "not_implemented",
    );
    HttpResponse::new(501, "Not Implemented", body.into_bytes())
}

/// llama-server's `/apply-template` (`HandleApplyTemplate`): the prompt a
/// Chat Completions body renders to, with the server's reasoning defaults
/// applied, without generating. `model` is optional, as outside
/// llama-server router mode.
pub fn handle_apply_template(
    request: &HttpRequest,
    backend: &Arc<dyn TextGenerationBackend>,
) -> Result<HttpResponse> {
    let mut parsed = unparsed_chat(backend);
    if let Some(response) = parse_request(request, backend, &mut parsed)? {
        return Ok(response);
    }
    // As in llama-server, `stream` is ignored: the prompt is one JSON
    // response.
    match backend.render_chat_prompt(&parsed.chat) {
        Ok(Some(prompt)) => {
            Ok(HttpResponse::new(200, "OK", rendered_prompt_json(&prompt).into_bytes()))
        }
        Ok(None) => Ok(not_implemented_on_this_model()),
        Err(failure) => match failure.kind() {
            ErrorKind::InvalidArgument => {
                Ok(error(400, "Bad Request", failure.message(), "invalid_prompt"))
            }
            ErrorKind::Length => {
                Ok(error(400, "Bad Request", failure.message(), "context_length_exceeded"))
            }
            _ => Err(failure),
        },
    }
}
