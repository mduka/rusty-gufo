//! The bounded HTTP/1.1 server for trusted-LAN model serving (Gufo's
//! `HttpServer` in `src/serving/api/api_routes.cpp`) on gufo-http-server's
//! hyper transport: up to `max_connections` connections serving a request
//! (503 beyond), sequential requests on a kept-alive connection when the
//! options enable it (else one request per connection), API-key
//! authentication on every route except `OPTIONS` and the health probes,
//! `Content-Length` or chunked request bodies, chunked streaming for
//! HTTP/1.1 and close-delimited streaming for HTTP/1.0.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};
use std::time::Instant;

use gufo_core::json::{self, Value};
use gufo_core::sampling::SamplingConfig;
use gufo_core::text::{Error, ErrorKind as TextErrorKind, GenerationErrorCode, Result, Token};
use gufo_core::utf8::Utf8Decoder;
use gufo_http_server::GufoHttpServerConfig;
use sha2::{Digest, Sha256};

use super::websocket::{WebSocket, is_websocket_upgrade};
use super::{
    Handler, HttpRequest, HttpResponse, HttpServerOptions, StreamLog, request_image_budget_bytes,
};
use crate::arbiter::ArbiterService;
use crate::asr_service::AsrService;
use crate::audio_asr_api::{handle_audio_asr_api_request, is_audio_asr_api_path};
use crate::audio_tts_api::{handle_audio_tts_api_request, is_audio_tts_api_path};
use crate::audio_websocket::{handle_asr_websocket, handle_tts_websocket};
use crate::backend::{
    FinishReason, GenerationRequest, GenerationResult, PromptProgress, SessionState,
    StreamCallbacks, TextGenerationBackend, start_complete,
};
use crate::embedding_service::EmbeddingService;
use crate::embeddings_api::{handle_embeddings_api_request, is_embeddings_api_path};
use crate::generation_metrics::{
    generation_log_details, generation_timings, prefill_tokens_per_second, prompt_progress_json,
    server_timing,
};
use crate::image_api::{ImageService, handle_image_api_request};
use crate::known_speakers_api::{handle_known_speakers_api_request, is_known_speakers_api_path};
use crate::logging::{self, LogLevel};
use crate::logprobs::{completion_logprobs, parse_logprobs, unicode_length};
use crate::metrics::{record_server_metrics, render_text_metrics};
use crate::openai_chat::{
    ApiCompat, ResponsesReasoningTarget, count_openai_input_tokens, handle_apply_template,
    handle_openai_chat, handle_openai_chat_input_tokens, sse,
};
use crate::rerank_api::{handle_rerank_api_request, is_rerank_api_path};
use crate::rerank_service::RerankService;
use crate::sampling_request::{parse_sampling_config, read_integer};
use crate::sdapi;
use crate::stop_sequences::{StopSequenceFormat, parse_stop_sequences};
use crate::tts_service::TtsService;
use crate::util::{random_id, unix_time};
use crate::video_api::{handle_video_api_request, is_video_api_path};
use crate::video_jobs::VideoJobService;

// Before the submodules, which use it.
macro_rules! try_response {
    ($expression:expr) => {
        match $expression {
            Ok(value) => value,
            Err(response) => return Ok(response),
        }
    };
}

mod completions;
mod connection;
mod llama;
mod requests;

use completions::*;
pub use connection::*;
use gufo_http::request::MAXIMUM_FIELDS;
use llama::*;
use requests::*;

/// The model services a server fronts besides the text backend.
#[derive(Default, Clone)]
pub struct HttpServices {
    /// `gufo arbiter`: serves only the arbiter's routes.
    pub arbiter: Option<Arc<ArbiterService>>,
    pub video_jobs: Option<Arc<VideoJobService>>,
    pub tts: Option<Arc<TtsService>>,
    pub asr: Option<Arc<AsrService>>,
    pub images: Option<Arc<ImageService>>,
    pub embeddings: Option<Arc<EmbeddingService>>,
    pub rerank: Option<Arc<RerankService>>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// Delivers SIGINT and SIGTERM to the returned iterator, which blocks
/// until one arrives (no polling); a second one exits with `128 + signal`.
fn watch_shutdown_signals() -> std::io::Result<signal_hook::iterator::Signals> {
    use signal_hook::consts::{SIGINT, SIGTERM};
    let received = Arc::new(AtomicBool::new(false));
    for number in [SIGINT, SIGTERM] {
        // Checked before the flag is set: only a repeated signal exits.
        signal_hook::flag::register_conditional_shutdown(number, 128 + number, received.clone())?;
        signal_hook::flag::register(number, received.clone())?;
    }
    signal_hook::iterator::Signals::new([SIGINT, SIGTERM])
}

/// Routes that answer without the API key, as llama-server's public
/// endpoints: the health probes and the root, which llama-swap requests to
/// preload a model.
fn is_public_path(path: &str) -> bool {
    matches!(path, "/" | "/health" | "/v1/health" | "/healthz")
}

/// The only value of header `name`: `Ok(None)` when absent, `Err` when
/// repeated.
fn single_header<'r>(
    request: &'r HttpRequest,
    name: &str,
) -> std::result::Result<Option<&'r str>, ()> {
    let mut found = None;
    for (header, value) in &request.headers {
        if header.eq_ignore_ascii_case(name) {
            if found.is_some() {
                return Err(());
            }
            found = Some(value.as_str());
        }
    }
    Ok(found)
}

/// Whether `request` may use the server: no key is configured, the route is
/// public, or it carries the key as `Authorization: Bearer KEY`, else as
/// `X-Api-Key: KEY` (Anthropic clients, as llama-server accepts), else, on a
/// WebSocket upgrade, as the `openai-insecure-api-key.KEY` subprotocol
/// browsers use because they cannot set headers.
fn is_authorized(request: &HttpRequest, key_hash: &str) -> bool {
    if key_hash.is_empty() || is_public_path(&request.path) {
        return true;
    }
    // Comparing digests does not disclose matching prefixes of the key.
    let matches = |key: &str| sha256_hex(key.as_bytes()) == key_hash;
    match single_header(request, "authorization") {
        Err(()) => return false,
        Ok(Some(credential)) => {
            let Some(space) = credential.find(' ') else {
                return false;
            };
            return credential[..space].eq_ignore_ascii_case("bearer")
                && matches(credential[space + 1..].trim_start_matches(' '));
        }
        Ok(None) => {}
    }
    match single_header(request, "x-api-key") {
        Err(()) => return false,
        Ok(Some(key)) => return matches(key.trim_matches(' ')),
        Ok(None) => {}
    }
    const SUBPROTOCOL: &str = "openai-insecure-api-key.";
    is_websocket_upgrade(request)
        && request
            .header("Sec-WebSocket-Protocol")
            .split(',')
            .map(|protocol| protocol.trim_matches([' ', '\t']))
            .find_map(|protocol| protocol.strip_prefix(SUBPROTOCOL))
            .is_some_and(matches)
}

/// A Prometheus scrape (`PrometheusText`).
fn prometheus_text(body: String) -> HttpResponse {
    HttpResponse::new(200, "OK", body).with_header("Content-Type", "text/plain; version=0.0.4")
}

fn dump(value: &Value) -> Vec<u8> {
    value.dump().unwrap_or_default().into_bytes()
}

fn ok(value: &Value) -> HttpResponse {
    HttpResponse::new(200, "OK", dump(value))
}

/// The error body of this file (`Err`).
fn err(status: u16, reason: &str, message: &str, kind: &str, code: &str) -> HttpResponse {
    let body = Value::object().with(
        "error",
        Value::object().with("message", message).with("type", kind).with("code", code),
    );
    HttpResponse::new(status, reason, dump(&body))
}

fn usage_json(result: &GenerationResult) -> Value {
    let predicted_per_second = if result.decode_ms > 0.0 && result.completion_tokens > 0 {
        result.completion_tokens as f64 / (result.decode_ms / 1000.0)
    } else {
        0.0
    };
    Value::object()
        .with("prompt_tokens", result.prompt_tokens)
        .with("completion_tokens", result.completion_tokens)
        .with("total_tokens", result.prompt_tokens + result.completion_tokens)
        .with(
            "prompt_tokens_details",
            Value::object().with("cached_tokens", result.cached_prompt_tokens),
        )
        .with("cached_tokens", result.cached_prompt_tokens)
        .with("prompt_tokens_per_second", prefill_tokens_per_second(result))
        .with("completion_tokens_per_second", predicted_per_second)
        .with("draft_tokens", result.draft_tokens)
        .with("draft_tokens_accepted", result.draft_accepted_tokens)
}

fn with_timing(mut response: HttpResponse, result: &GenerationResult) -> HttpResponse {
    record_server_metrics(result);
    response.headers.push(("Server-Timing".into(), server_timing(result)));
    response.log_details = generation_log_details(result);
    response
}

struct Shared {
    backend: Option<Arc<dyn TextGenerationBackend>>,
    services: HttpServices,
    options: HttpServerOptions,
    api_key_hash: String,
    routes: RwLock<Vec<(String, String, Handler)>>,
    stopped: AtomicBool,
    next_request: AtomicU64,
    /// Runs once when the backend reports a failure only a restart recovers.
    fatal_failure_hook: OnceLock<Box<dyn Fn(GenerationErrorCode) + Send + Sync>>,
    fatal_failure_reported: AtomicBool,
}

/// The backend's permanent failure (a lost device, a failed scheduler) or
/// the embedding, rerank or image service's lost device, if any; the first
/// observation runs the hook. Health, readiness and generation answer 503
/// with its code from then on.
fn fatal_failure(shared: &Shared) -> Option<GenerationErrorCode> {
    let code = shared.backend.as_ref().and_then(|b| b.fatal_failure()).or_else(|| {
        let embeddings = shared.services.embeddings.as_ref();
        let rerank = shared.services.rerank.as_ref();
        let images = shared.services.images.as_ref();
        (embeddings.is_some_and(|e| e.device_lost())
            || rerank.is_some_and(|r| r.device_lost())
            || images.is_some_and(|i| i.device_lost()))
        .then_some(GenerationErrorCode::DeviceLost)
    })?;
    if !shared.fatal_failure_reported.swap(true, Ordering::AcqRel)
        && let Some(hook) = shared.fatal_failure_hook.get()
        && catch_unwind(AssertUnwindSafe(|| hook(code))).is_err()
    {
        logging::error(
            "server",
            &format!("event=fatal_failure_hook_failed code={}", code.stable_code()),
        );
    }
    Some(code)
}

/// Health, readiness and generation share one body after a permanent
/// failure: `status` as health and readiness report it, `error` as the API.
fn fatal_failure_response(code: GenerationErrorCode) -> HttpResponse {
    let body = Value::object().with("status", code.stable_code()).with(
        "error",
        Value::object()
            .with("message", code.restart_message().unwrap_or("restart required"))
            .with("type", "server_error")
            .with("code", code.stable_code()),
    );
    HttpResponse::new(503, "Service Unavailable", dump(&body))
        .with_header("Content-Type", "application/json")
}

pub struct HttpServer {
    host: String,
    requested_port: i32,
    port: AtomicU16,
    server: OnceLock<gufo_http_server::GufoHttpServer>,
    shared: Arc<Shared>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

impl HttpServer {
    pub fn new(
        host: impl Into<String>,
        port: i32,
        backend: Option<Arc<dyn TextGenerationBackend>>,
        services: HttpServices,
        options: HttpServerOptions,
    ) -> Result<Self> {
        if options.max_request_body_bytes == 0 || options.max_connections == 0 {
            return Err(Error::invalid("HTTP server limits must be positive"));
        }
        let api_key_hash = if options.api_key.is_empty() {
            String::new()
        } else {
            sha256_hex(options.api_key.as_bytes())
        };
        let server = Self {
            host: host.into(),
            requested_port: port,
            port: AtomicU16::new(u16::try_from(port).unwrap_or(0)),
            server: OnceLock::new(),
            shared: Arc::new(Shared {
                backend,
                services,
                options,
                api_key_hash,
                routes: RwLock::new(Vec::new()),
                stopped: AtomicBool::new(false),
                next_request: AtomicU64::new(0),
                fatal_failure_hook: OnceLock::new(),
                fatal_failure_reported: AtomicBool::new(false),
            }),
        };
        server.register_routes();
        Ok(server)
    }

    /// Runs `hook` once, on the listener or a request thread, when the
    /// backend reports a failure only a restart recovers (a lost device, a
    /// failed scheduler); it decides how the process exits.
    pub fn on_fatal_failure(&self, hook: impl Fn(GenerationErrorCode) + Send + Sync + 'static) {
        let _ = self.shared.fatal_failure_hook.set(Box::new(hook));
    }

    pub fn add(&self, method: &str, path: &str, handler: Handler) {
        self.shared.routes.write().unwrap_or_else(|e| e.into_inner()).push((
            method.into(),
            path.into(),
            handler,
        ));
    }

    fn add_fn(
        &self,
        method: &str,
        path: &str,
        handler: fn(&HttpRequest, &Arc<dyn TextGenerationBackend>) -> Result<HttpResponse>,
    ) {
        self.add(method, path, Arc::new(handler));
    }

    fn register_routes(&self) {
        if self.shared.backend.is_none() {
            return;
        }
        // OpenAI
        self.add_fn("POST", "/v1/completions", openai_completions);
        self.add_fn("POST", "/v1/chat/completions", handle_openai_chat);
        self.add_fn("POST", "/v1/chat/completions/input_tokens", handle_openai_chat_input_tokens);
        let semantics = Semantics {
            compat: self.shared.options.api_compat,
            target: self.shared.options.responses_reasoning_target,
        };
        self.add(
            "POST",
            "/v1/responses",
            Arc::new(move |request, backend| openai_responses(request, backend, semantics)),
        );
        self.add(
            "POST",
            "/v1/responses/input_tokens",
            Arc::new(move |request, backend| {
                openai_responses_input_tokens(request, backend, semantics)
            }),
        );
        self.add_fn("POST", "/v1/embeddings", not_implemented);
        // Anthropic
        self.add(
            "POST",
            "/v1/messages",
            Arc::new(move |request, backend| anthropic_messages(request, backend, semantics)),
        );
        self.add(
            "POST",
            "/v1/messages/count_tokens",
            Arc::new(move |request, backend| anthropic_count_tokens(request, backend, semantics)),
        );
        self.add_fn("GET", "/lora-adapters", lora_adapters);
        self.add_fn("POST", "/lora-adapters", replace_lora_adapters);
        // llama-server
        self.add_fn("POST", "/v1/rerank", not_implemented);
        self.add_fn("POST", "/v1/reranking", not_implemented);
        self.add_fn("POST", "/rerank", not_implemented);
        self.add_fn("POST", "/reranking", not_implemented);
        self.add_fn("POST", "/v2/rerank", not_implemented);
        self.add_fn("POST", "/infill", not_implemented);
        self.add_fn("POST", "/completion", llama_completion);
        self.add_fn("POST", "/apply-template", handle_apply_template);
        self.add_fn("POST", "/tokenize", llama_tokenize);
        self.add_fn("POST", "/detokenize", llama_detokenize);
        self.add_fn("GET", "/props", llama_props);
        self.add_fn("GET", "/slots", llama_slots);
        self.add_fn("GET", "/v1/slots", llama_slots);
        // sdapi
        self.add_fn("POST", "/sdapi/v1/txt2img", not_implemented);
        self.add_fn("POST", "/sdapi/v1/img2img", not_implemented);
        self.add_fn("GET", "/sdapi/v1/loras", not_implemented);
    }

    /// Binds and listens (backlog 128).
    pub fn start(&self) -> std::result::Result<(), String> {
        if self.server.get().is_some() || self.shared.stopped.load(Ordering::Acquire) {
            return Err("HTTP server has already been started or stopped".into());
        }
        let options = &self.shared.options;
        let handler_shared = self.shared.clone();
        let failure_shared = self.shared.clone();
        let liveness_shared = self.shared.clone();
        let server = gufo_http_server::server_start(GufoHttpServerConfig {
            host: self.host.clone(),
            port: self.requested_port,
            max_request_body_bytes: options.max_request_body_bytes,
            max_connections: options.max_connections,
            sse_heartbeat_interval: options.sse_heartbeat_interval,
            keep_alive: options.keep_alive,
            keep_alive_idle_timeout: options.keep_alive_idle_timeout,
            max_requests_per_connection: options.max_requests_per_connection,
            handler: Box::new(move |request, responder| {
                dispatch_request(&handler_shared, request, responder);
            }),
            // Polled even while every request worker blocks writing to a
            // slow client, so a lost device is acted on.
            device_lost: Some(Box::new(move || fatal_failure(&failure_shared).is_some())),
            // Answers a health poll the connection budget refused, from the
            // function the dispatched route calls.
            liveness: Some(Box::new(move |buf| liveness_answer(&liveness_shared, buf))),
        })?;
        self.port.store(gufo_http_server::server_port(&server), Ordering::Release);
        self.server
            .set(server)
            .map_err(|_| "HTTP server has already been started or stopped".to_owned())
    }

    pub fn port(&self) -> u16 {
        self.port.load(Ordering::Acquire)
    }

    /// Serves until `stop`, then returns once every connection and the
    /// handlers it started have finished. With `handle_signals` (the CLI),
    /// SIGINT or SIGTERM stops the server and cancels active requests, so
    /// dropping the backend afterwards drains accepted disk writes; the
    /// handlers stay for the rest of the process, and a second signal exits
    /// at once. Embedded callers keep their own handlers and call `stop`.
    pub fn run(&self, handle_signals: bool) {
        let Some(server) = self.server.get() else {
            return;
        };
        let signals = match handle_signals.then(watch_shutdown_signals).transpose() {
            Ok(signals) => signals,
            Err(error) => {
                logging::error("server", &format!("event=signal_setup_failed error=\"{error}\""));
                return;
            }
        };
        let options = &self.shared.options;
        logging::info(
            "server",
            &format!(
                "event=listening address=http://{}:{} auth={} max_connections={} max_body_bytes={}",
                url_host(&self.host),
                self.port(),
                if options.api_key.is_empty() { "off" } else { "bearer" },
                options.max_connections,
                options.max_request_body_bytes
            ),
        );
        std::thread::scope(|scope| {
            let closer = signals.as_ref().map(signal_hook::iterator::Signals::handle);
            if let Some(mut signals) = signals {
                scope.spawn(move || {
                    if let Some(received) = signals.forever().next() {
                        logging::info(
                            "server",
                            &format!("event=shutdown_requested signal={received}"),
                        );
                        self.stop();
                    }
                });
            }
            if let Err(error) = gufo_http_server::server_run(server) {
                logging::error("server", &format!("event=run_failed error=\"{error}\""));
            }
            if let Some(closer) = closer {
                closer.close();
            }
        });
    }

    /// Closes the listener and every connection; `run` returns once their
    /// handlers have finished.
    pub fn stop(&self) {
        let was_stopped = self.shared.stopped.swap(true, Ordering::AcqRel);
        if !was_stopped && let Some(server) = self.server.get() {
            gufo_http_server::server_stop(server);
        }
    }
}

impl Drop for HttpServer {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Health and the transport's slot-free poll both answer from here
/// (`health_answer`), so a poller cannot read a busy server as a dead one.
/// Loss is consulted, not assumed: `fatal_failure` is also where the hook
/// fires.
fn health_answer(shared: &Shared) -> HttpResponse {
    if let Some(code) = fatal_failure(shared) {
        return fatal_failure_response(code);
    }
    ok(&Value::object().with("status", "ok"))
}

fn service_unavailable(message: &str, code: &str) -> HttpResponse {
    err(503, "Service Unavailable", message, "server_error", code)
}

fn handle_request(shared: &Shared, request: &HttpRequest) -> Result<HttpResponse> {
    if !is_authorized(request, &shared.api_key_hash) {
        return Ok(err(
            401,
            "Unauthorized",
            "missing or invalid API key",
            "authentication_error",
            "invalid_api_key",
        )
        .with_header("WWW-Authenticate", "Bearer"));
    }
    let services = &shared.services;
    let backend_ready = shared.backend.as_ref().is_some_and(|b| b.ready());
    let method = request.method.as_str();
    let path = request.path.as_str();
    // `/health` and `/ready` are native and match llama-server; `/healthz`
    // and `/readyz` serve Kubernetes-style probes unmodified. `GET /`
    // answers like `/health`, so llama-swap's Load button and startup
    // preload, which request the upstream root, succeed once loading ends.
    if method == "GET" && matches!(path, "/" | "/health" | "/v1/health" | "/healthz") {
        return Ok(health_answer(shared));
    }
    if let Some(arbiter) = &services.arbiter {
        return Ok(arbiter.handle(request));
    }
    if method == "GET" && matches!(path, "/ready" | "/v1/ready" | "/readyz") {
        if let Some(code) = fatal_failure(shared) {
            return Ok(fatal_failure_response(code));
        }
        let tts_ready = services.tts.is_some();
        let asr_ready = services.asr.is_some();
        let video_ready = services.video_jobs.as_ref().is_some_and(|v| v.ready());
        let embeddings_ready = services.embeddings.as_ref().is_some_and(|e| e.ready());
        let rerank_ready = services.rerank.as_ref().is_some_and(|r| r.ready());
        if !(backend_ready
            || video_ready
            || tts_ready
            || asr_ready
            || embeddings_ready
            || rerank_ready
            || services.images.is_some())
        {
            return Ok(service_unavailable("model service is not ready", "not_ready"));
        }
        let model = match (&shared.backend, &services.asr, &services.tts, &services.images) {
            (Some(backend), _, _, _) if backend_ready => backend.model_id(),
            (_, Some(asr), _, _) if asr_ready => asr.model_id(),
            (_, _, Some(tts), _) if tts_ready => tts.model_id(),
            _ if embeddings_ready => {
                services.embeddings.as_ref().map_or_else(String::new, |e| e.model_id())
            }
            _ if rerank_ready => {
                services.rerank.as_ref().map_or_else(String::new, |r| r.model_id())
            }
            (_, _, _, Some(images)) => images.model_id().to_owned(),
            _ => "minimax-h3".to_owned(),
        };
        return Ok(ok(&Value::object().with("status", "ready").with("model", model)));
    }
    if method == "GET" && matches!(path, "/v1/models" | "/models") {
        return Ok(list_models(shared.backend.as_ref(), services));
    }
    if matches!(path, "/v1/images/generations" | "/v1/images/edits") {
        return match &services.images {
            Some(images) => handle_image_api_request(request, images),
            None => Ok(service_unavailable(
                "image service is not configured",
                "image_service_unavailable",
            )),
        };
    }
    // An image server answers every A1111 route; a text server keeps the
    // 501 stubs of the route table.
    if let Some(images) = &services.images
        && sdapi::is_sdapi_path(path)
    {
        return Ok(sdapi::handle_sdapi_request(request, images));
    }
    if path == "/v1/audio/speech/stream" {
        return match services.tts.as_ref() {
            Some(tts) => handle_tts_websocket(request, tts),
            None => Ok(service_unavailable("TTS is not configured", "tts_service_unavailable")),
        };
    }
    if path == "/v1/realtime" {
        return match services.asr.as_ref() {
            Some(asr) => handle_asr_websocket(request, asr),
            None => Ok(service_unavailable("ASR is not configured", "asr_service_unavailable")),
        };
    }
    if is_video_api_path(path) {
        return match services.video_jobs.as_ref().filter(|v| v.ready()) {
            Some(video) => handle_video_api_request(request, video),
            None => Ok(service_unavailable(
                "MiniMax H3 video service is not configured",
                "video_service_unavailable",
            )),
        };
    }
    if is_audio_tts_api_path(path) {
        return match services.tts.as_ref() {
            Some(tts) => handle_audio_tts_api_request(request, tts),
            None => Ok(service_unavailable(
                "Qwen3-TTS audio service is not configured",
                "tts_service_unavailable",
            )),
        };
    }
    if is_audio_asr_api_path(path) {
        return match services.asr.as_ref() {
            Some(asr) => handle_audio_asr_api_request(request, asr),
            None => Ok(service_unavailable(
                "Qwen3-ASR service is not configured",
                "asr_service_unavailable",
            )),
        };
    }
    // rusty-gufo: known speakers and diarization without a transcription.
    if is_known_speakers_api_path(path) {
        return match services.asr.as_ref() {
            Some(asr) => handle_known_speakers_api_request(request, asr),
            None => Ok(service_unavailable("ASR is not configured", "asr_service_unavailable")),
        };
    }
    // Handled before the route table. An embedding-only server has no text
    // backend, and the stub route must not shadow the service when a backend
    // exists.
    if is_embeddings_api_path(path)
        && let Some(embeddings) = &services.embeddings
    {
        if let Some(code) = fatal_failure(shared) {
            return Ok(fatal_failure_response(code));
        }
        if !embeddings.ready() {
            return Ok(service_unavailable(
                "EmbeddingGemma 2 service is not ready",
                "embedding_service_unavailable",
            ));
        }
        let response = handle_embeddings_api_request(request, embeddings)?;
        // The request that finds the device lost runs the shutdown hook.
        if let Some(code) = fatal_failure(shared) {
            return Ok(fatal_failure_response(code));
        }
        return Ok(response);
    }
    // Likewise: without a rerank service the llama-server stubs answer.
    if is_rerank_api_path(path)
        && let Some(rerank) = &services.rerank
    {
        if let Some(code) = fatal_failure(shared) {
            return Ok(fatal_failure_response(code));
        }
        if !rerank.ready() {
            return Ok(service_unavailable(
                "rerank service is not ready",
                "rerank_service_unavailable",
            ));
        }
        let response = handle_rerank_api_request(request, rerank);
        // The request that finds the device lost runs the shutdown hook.
        if let Some(code) = fatal_failure(shared) {
            return Ok(fatal_failure_response(code));
        }
        return Ok(response);
    }
    // One model class per process: the text backend's registry, else the
    // embedding service's, else the ASR service's, else the rerank service's
    // (`MetricsEndpoint`); other servers answer 404.
    if method == "GET" && (path == "/metrics" || path == "/v1/metrics") {
        if let Some(backend) = &shared.backend {
            return llama_metrics(request, backend);
        }
        if let Some(embeddings) = &services.embeddings {
            return Ok(prometheus_text(embeddings.render_metrics()));
        }
        if let Some(asr) = &services.asr {
            return Ok(prometheus_text(asr.render_metrics()));
        }
        if let Some(rerank) = &services.rerank {
            return Ok(prometheus_text(rerank.render_metrics()));
        }
    }
    if let Some(backend) = &shared.backend {
        let handler = shared
            .routes
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|(m, p, _)| m == method && p == path)
            .map(|(_, _, handler)| handler.clone());
        if let Some(handler) = handler {
            // Unimplemented stubs too: nothing reaches the failed backend.
            if method == "POST"
                && let Some(code) = fatal_failure(shared)
            {
                return Ok(fatal_failure_response(code));
            }
            return handler(request, backend);
        }
    }
    Ok(err(404, "Not Found", "no route for this path", "invalid_request_error", "not_found"))
}
