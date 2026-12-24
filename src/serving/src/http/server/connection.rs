//! What the transport hands the server: one request to dispatch and answer
//! (Gufo's `HttpServer::dispatch_request`), and the responder that answers
//! while the model loads. gufo-http-server reads, frames and writes; this
//! file turns its requests into [`HttpRequest`]s and the routes' responses
//! into its calls.

use gufo_http_server::{
    GufoHttpRequest, GufoHttpResponder, GufoLoadingResponder, respond_buffered,
    respond_stream_begin, respond_websocket, stream_abort_deferred, stream_end, stream_write,
};

use super::*;

/// Holds the listen port while a model loads and answers every request with
/// llama-server's loading reply, 503 `Loading model`, `/health` included
/// (upstream `LoadingResponder`): a poller can tell a loading
/// server from a dead one, and a client that treats a 200 health check as
/// readiness keeps waiting instead of sending work to a server that cannot
/// serve it. Best effort: when the address cannot be bound, or for port 0,
/// nothing listens and the caller proceeds as without it. Stopping (or
/// dropping) releases the port for [`HttpServer::start`].
///
/// Beside the `error` object the body reports the load stage as top-level
/// `progress` (0 to 1) and `message`, which llama-swap v269 and later show
/// and use to restart `healthCheckTimeout` whenever `progress` changes.
pub struct LoadingResponder {
    stage: LoadStage,
    listening: bool,
}

/// Where a [`LoadingResponder`] takes its load stage from; a handle that
/// reports stages from elsewhere. Without a responder it reports nowhere.
#[derive(Clone, Default)]
pub struct LoadStage(Option<Arc<GufoLoadingResponder>>);

impl LoadStage {
    /// Reports a stage in later replies (`SetProgress`). `progress` is
    /// clamped to [0, 1]; NaN, which would serialise as invalid JSON, reads
    /// as 0; an empty `message` keeps the previous one.
    pub fn set(&self, progress: f64, message: &str) {
        if let Some(responder) = &self.0 {
            gufo_http_server::loading_responder_set_progress(responder, progress, message);
        }
    }
}

impl LoadingResponder {
    pub fn start(host: &str, port: i32) -> Self {
        let responder = gufo_http_server::loading_responder_start(host, port).map(Arc::new);
        Self { listening: responder.is_some(), stage: LoadStage(responder) }
    }

    /// Reports a load stage in later replies; see [`LoadStage::set`]. Safe
    /// from any thread, before or after `stop`.
    pub fn set_progress(&self, progress: f64, message: &str) {
        self.stage.set(progress, message);
    }

    /// A handle that reports stages to this responder from elsewhere.
    pub fn stage(&self) -> LoadStage {
        self.stage.clone()
    }

    /// Whether the responder owns the listen socket.
    pub fn listening(&self) -> bool {
        self.listening
    }

    /// Stops answering and releases the port, once the connections in
    /// progress have ended (each within two seconds).
    pub fn stop(&mut self) {
        if std::mem::take(&mut self.listening)
            && let Some(responder) = &self.stage.0
        {
            gufo_http_server::loading_responder_stop(responder);
        }
    }
}

impl Drop for LoadingResponder {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Whether `host` is an address [`HttpServer::start`] can listen on
/// (`IsListenAddress`): IPv4, or IPv6 with an optional `%scope` (interface
/// name or index) for link-local addresses; never a name to resolve.
pub fn is_listen_address(host: &str) -> bool {
    gufo_http_server::is_listen_address(host)
}

/// `host` as the host part of a URL: IPv6 in brackets.
pub(super) fn url_host(host: &str) -> std::borrow::Cow<'_, str> {
    if host.contains(':') { format!("[{host}]").into() } else { host.into() }
}

pub(super) fn is_event_stream(response: &HttpResponse) -> bool {
    response.headers.iter().any(|(name, value)| {
        name.eq_ignore_ascii_case("content-type")
            && value.to_ascii_lowercase().starts_with("text/event-stream")
    })
}

/// Headers a browser may send cross-origin when its preflight names none
/// (`kDefaultCorsAllowHeaders`). Authorization is accepted so browser SDKs
/// that always send it still pass their CORS preflight; rusty-gufo adds
/// X-Api-Key, which `--api-key` accepts beside a bearer credential.
const DEFAULT_CORS_ALLOW_HEADERS: &str = "Content-Type, Authorization, X-Api-Key, Range";

/// RFC 9110 5.6.2 tchar.
fn is_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || "!#$%&'*+-.^_`|~".contains(c)
}

/// The header names a preflight asks for (`Access-Control-Request-Headers`,
/// every field joined), normalised to "a, b, c", or `None` when the request
/// names none or any entry is not an RFC 9110 token (`RequestedCorsHeaders`).
/// Empty list elements are skipped, as RFC 9110 5.6.1.2 requires of a
/// recipient. Browser SDKs add their own headers (the OpenAI SDK sends
/// `x-stainless-*`), so echoing the checked names lets every such client
/// through without a list to keep current; the wildcard `*` would not do,
/// because it never covers Authorization.
fn requested_cors_headers(request: &HttpRequest) -> Option<String> {
    let mut out = String::new();
    let requested = request
        .headers
        .iter()
        .filter(|(name, _)| name.eq_ignore_ascii_case("access-control-request-headers"));
    for (_, value) in requested {
        for entry in value.split(',') {
            let entry = entry.trim_matches([' ', '\t']);
            if entry.is_empty() {
                continue;
            }
            if !entry.chars().all(is_token_char) {
                return None;
            }
            if !out.is_empty() {
                out.push_str(", ");
            }
            out.push_str(entry);
        }
    }
    (!out.is_empty()).then_some(out)
}

/// The reply to a CORS preflight (`PreflightResponse`): 204 for every path,
/// so each route a browser calls (models, chat, audio, images, ...) passes
/// without a route list here.
fn preflight_response(request: &HttpRequest) -> HttpResponse {
    let allowed =
        requested_cors_headers(request).unwrap_or_else(|| DEFAULT_CORS_ALLOW_HEADERS.into());
    // The allowed headers follow the request; the origin is always `*`.
    HttpResponse::new(204, "No Content", Vec::new())
        .with_header("Access-Control-Allow-Headers", allowed)
        .with_header("Vary", "Access-Control-Request-Headers")
}

/// The headers every response carries before its own
/// (`BuildResponseHeaders`): a JSON content type unless it names one, and
/// CORS. The transport adds `Content-Length` and `Connection`.
fn build_response_headers(response: &HttpResponse) -> Vec<(String, String)> {
    let mut out = Vec::with_capacity(response.headers.len() + 4);
    if response.status != 101 && !response.has_header("content-type") {
        out.push(("Content-Type".into(), "application/json".into()));
    }
    out.push(("Access-Control-Allow-Origin".into(), "*".into()));
    out.push(("Access-Control-Allow-Methods".into(), "GET, POST, DELETE, OPTIONS".into()));
    if !response.has_header("access-control-allow-headers") {
        out.push(("Access-Control-Allow-Headers".into(), DEFAULT_CORS_ALLOW_HEADERS.into()));
    }
    out.extend(response.headers.iter().cloned());
    out
}

/// Frames a response for a caller that writes the bytes itself instead of
/// handing them to the transport (`WriteAnswerBytes`): status line, every
/// header from [`build_response_headers`] - so the header set has the one
/// home the pipeline uses - then `Content-Length` and `Connection`, the two
/// fields the transport normally adds. Returns the byte count, or 0 having
/// written nothing when `buf` cannot hold the whole reply. Assumes `response`
/// carries neither `Content-Length` nor `Connection` itself - true of the
/// health answers, the only ones framed here - because a second copy would
/// be a duplicate header on the wire.
fn write_answer_bytes(response: &HttpResponse, buf: &mut [u8]) -> usize {
    let mut head = format!("HTTP/1.1 {} {}\r\n", response.status, response.reason);
    for (name, value) in build_response_headers(response) {
        head.push_str(&name);
        head.push_str(": ");
        head.push_str(&value);
        head.push_str("\r\n");
    }
    head.push_str(&format!("Content-Length: {}\r\nConnection: close\r\n\r\n", response.body.len()));
    let total = head.len() + response.body.len();
    if total > buf.len() {
        logging::error(
            "http",
            &format!("event=liveness_reply_too_small bytes={total} capacity={}", buf.len()),
        );
        return 0;
    }
    buf[..head.len()].copy_from_slice(head.as_bytes());
    buf[head.len()..total].copy_from_slice(&response.body);
    total
}

/// Answers a health poll the connection budget refused, for the transport's
/// liveness lane. No request slot exists on this path, so the answer reaches
/// the failure flags only, never a queue, a batch or a device call, which is
/// what keeps it from taking work past the budget; the device-loss watcher
/// makes the same call every 100 ms. A reply that cannot be framed, or a
/// panic, returns 0 and the poll is closed unanswered.
pub(super) fn liveness_answer(shared: &Shared, buf: &mut [u8]) -> usize {
    catch_unwind(AssertUnwindSafe(|| write_answer_bytes(&health_answer(shared), buf)))
        .unwrap_or_else(|_| {
            logging::error("http", "event=liveness_reply_failed");
            0
        })
}

/// A handler's panic, as Gufo's dispatcher reports an exception that is not
/// a `std::exception`.
fn panic_error() -> Error {
    Error::runtime("unknown server error")
}

/// Answers one request on the transport's handler thread: a refused request
/// with its error, `OPTIONS` with the 204 preflight, any other through the
/// routes; then
/// the response as a WebSocket session, a stream or one buffer, and the
/// request log line.
pub(super) fn dispatch_request(
    shared: &Shared,
    view: GufoHttpRequest,
    responder: &mut GufoHttpResponder,
) {
    let start = Instant::now();
    let elapsed_ms = || start.elapsed().as_secs_f64() * 1e3;
    let cancel = view.cancel;
    let request = HttpRequest {
        method: view.method,
        path: view.path,
        query: view.query,
        body: Vec::from(view.body),
        headers: view
            .headers
            .into_iter()
            .map(|(name, value)| (name, String::from_utf8_lossy(&value).into_owned()))
            .collect(),
        is_cancelled: Some(Arc::new(move || gufo_http_server::cancel_is_cancelled(&cancel))),
        request_id: format!("r{}", shared.next_request.fetch_add(1, Ordering::Relaxed) + 1),
        client_id: if view.client_addr.is_empty() { "anonymous".into() } else { view.client_addr },
        image_budget_bytes: request_image_budget_bytes(shared.options.max_request_body_bytes),
    };
    // Successful health, metrics and video status polling stay quiet at the
    // default level; debug shows them, to tell whether anything arrives.
    let log_request = matches!(request.method.as_str(), "POST" | "DELETE")
        || request.path == "/v1/models"
        || request.path.ends_with("/content")
        || request.path == "/v1/realtime"
        || request.path == "/v1/audio/speech/stream";
    let request_level = if log_request { LogLevel::Info } else { LogLevel::Debug };
    // The transport refuses a request it could not read whole; the reply
    // carries the usual headers and log line.
    if view.rejection.is_none() && logging::enabled(request_level) {
        logging::log(
            request_level,
            "http",
            &format!(
                "request={} event=received method={} path={} body_bytes={}",
                request.request_id,
                request.method,
                request.path,
                request.body.len()
            ),
        );
    }
    let outcome = match view.rejection {
        Some(413) => Ok(err(
            413,
            "Payload Too Large",
            "request body is too large",
            "invalid_request_error",
            "payload_too_large",
        )),
        Some(431) => Ok(err(
            431,
            "Request Header Fields Too Large",
            &format!("request has more than {MAXIMUM_FIELDS} header fields"),
            "invalid_request_error",
            "request_header_fields_too_large",
        )),
        Some(400) => {
            Ok(err(400, "Bad Request", "malformed request", "invalid_request_error", "bad_request"))
        }
        Some(_) => Ok(err(
            500,
            "Internal Server Error",
            "internal server error",
            "internal_error",
            "server_exception",
        )),
        None if request.method == "OPTIONS" => Ok(preflight_response(&request)),
        None => catch_unwind(AssertUnwindSafe(|| handle_request(shared, &request)))
            .unwrap_or_else(|_| Err(panic_error())),
    };
    let mut response = match outcome {
        Ok(response) => response,
        Err(error) => {
            fail(responder, &request, &error, false, 0, elapsed_ms());
            fatal_failure(shared);
            return;
        }
    };
    response.headers.push(("X-Request-ID".into(), request.request_id.clone()));
    let status = response.status;
    // Read before the body leaves with the response.
    let error_code = error_code(&response);
    let mut connected = true;
    if let Some(handler) = response.websocket.take() {
        // The session runs on this thread inside the call; the request is
        // logged once it ends.
        let failed = Arc::new(AtomicBool::new(false));
        let session_failed = failed.clone();
        connected = respond_websocket(
            responder,
            status,
            &build_response_headers(&response),
            Box::new(move |session| {
                let socket = WebSocket::new(session);
                if catch_unwind(AssertUnwindSafe(|| handler(&socket))).is_err() {
                    session_failed.store(true, Ordering::Release);
                }
            }),
        );
        if failed.load(Ordering::Acquire) {
            let error = panic_error();
            fail(responder, &request, &error, true, status, elapsed_ms());
            fatal_failure(shared);
            return;
        }
    } else if let Some(body) = response.streaming_body.take() {
        // Text streams commit their headers when generation starts, so an
        // earlier failure still answers with a real status.
        let deferred = response.defer_stream_headers;
        match respond_stream_begin(
            responder,
            status,
            &build_response_headers(&response),
            is_event_stream(&response),
            deferred,
            None,
        ) {
            None => connected = false,
            Some(mut stream) => {
                let mut started = !deferred;
                let mut writer = |piece: &[u8]| {
                    if !connected {
                        return false;
                    }
                    started = true;
                    connected = stream_write(&mut stream, piece);
                    connected
                };
                let streamed = catch_unwind(AssertUnwindSafe(|| body(&mut writer)))
                    .unwrap_or_else(|_| Err(panic_error()));
                if let Err(error) = streamed {
                    if started {
                        stream_end(stream, false);
                    } else {
                        stream_abort_deferred(stream, responder);
                    }
                    fail(responder, &request, &error, started, status, elapsed_ms());
                    fatal_failure(shared);
                    return;
                }
                fatal_failure(shared);
                // An SSE error is a complete protocol response; a failed raw
                // PCM stream must stay incomplete, or it looks like shorter
                // audio.
                let complete = response.stream_log.as_ref().is_none_or(|log| {
                    let log = lock(log);
                    log.error_code.is_empty() || log.error_event_sent
                });
                connected = stream_end(stream, complete) && connected;
            }
        }
    } else {
        fatal_failure(shared);
        connected = respond_buffered(
            responder,
            status,
            &build_response_headers(&response),
            std::mem::take(&mut response.body),
        );
    }
    let mut outcome = if connected { "completed" } else { "disconnected" };
    if let Some(log) = &response.stream_log {
        let log = lock(log);
        response.log_details = log.details.clone();
        if !log.error_code.is_empty() {
            outcome = "stream_error";
            response.log_details += &format!(" error_code={}", log.error_code);
        }
    }
    if let Some(code) = error_code {
        response.log_details += &format!(" error_code={code}");
    }
    logging::log_request(
        &request.request_id,
        &request.method,
        &request.path,
        response.status,
        elapsed_ms(),
        &response.log_details,
        outcome,
        request_level,
    );
    fatal_failure(shared);
}

/// The `code` of a failed response's error body, for the request log.
fn error_code(response: &HttpResponse) -> Option<String> {
    if response.status < 400 {
        return None;
    }
    let body = json::parse(&response.body).ok()?;
    Some(body.find("error")?.member_str("code", ""))
}

/// A failure of the handler or of a started response (a C++ exception at
/// the dispatcher): logs it and, unless the response already started,
/// answers with the generation status or 500.
pub(super) fn fail(
    responder: &mut GufoHttpResponder,
    request: &HttpRequest,
    error: &Error,
    response_started: bool,
    started_status: u16,
    duration_ms: f64,
) {
    let message = if error.message().is_empty() { "generation failed" } else { error.message() };
    let (mut response, code) = match error.generation_code() {
        Some(code) => {
            let status = code.http_status();
            let reason = match status {
                408 => "Request Timeout",
                429 => "Too Many Requests",
                507 => "Insufficient Storage",
                _ => "Service Unavailable",
            };
            let mut response = err(status, reason, message, "server_error", code.stable_code());
            // A memory refusal names its bytes in the error and under
            // `usage.gufo` (`TextGenerationErrorResponse`).
            let (required, remaining) = (error.required_bytes(), error.remaining_bytes());
            if required.is_some() || remaining.is_some() {
                let mut detail = Value::object()
                    .with("message", message)
                    .with("type", "server_error")
                    .with("code", code.stable_code());
                let mut gufo = Value::object().with("code", code.stable_code());
                for (name, bytes) in [("required_bytes", required), ("remaining_bytes", remaining)]
                {
                    if let Some(bytes) = bytes {
                        detail.set(name, bytes);
                        gufo.set(name, bytes);
                    }
                }
                let body = Value::object()
                    .with("error", detail)
                    .with("usage", Value::object().with("gufo", gufo));
                response.body = dump(&body);
            }
            if code.retryable() {
                response = response.with_header("Retry-After", "1");
            }
            (response, code.stable_code())
        }
        None => {
            // Retain the cause in logs alongside the client's stable code.
            logging::error(
                "http",
                &format!("request={} event=server_exception reason={message}", request.request_id),
            );
            (
                err(500, "Internal Server Error", message, "internal_error", "server_exception"),
                "server_exception",
            )
        }
    };
    response = response.with_header("X-Request-ID", request.request_id.clone());
    logging::log_request(
        &request.request_id,
        &request.method,
        &request.path,
        if response_started { started_status } else { response.status },
        duration_ms,
        &format!("error_code={code}"),
        if response_started { "stream_error" } else { "failed" },
        LogLevel::Info,
    );
    if !response_started {
        let headers = build_response_headers(&response);
        respond_buffered(responder, response.status, &headers, response.body);
    }
}
