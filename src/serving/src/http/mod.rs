//! The bounded HTTP/1.1 transport (`src/cli/serve/http_server.{hpp,cpp}`):
//! request and response types shared by every API, the server with its
//! routes, and WebSocket upgrades.

pub mod server;
pub mod websocket;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use gufo_core::text::{CancellationCheck, Result};

use crate::backend::TextGenerationBackend;
use crate::image_url::MAX_ENCODED_IMAGE_BYTES;
use crate::openai_chat::{ApiCompat, ResponsesReasoningTarget};
use websocket::WebSocket;

pub struct HttpRequest {
    /// `GET`, `POST`, ...
    pub method: String,
    /// The target without its query, e.g. `/v1/chat/completions`.
    pub path: String,
    /// The raw query string without the leading `?`.
    pub query: String,
    pub body: Vec<u8>,
    pub headers: Vec<(String, String)>,
    /// Polls the client socket for a disconnect.
    pub is_cancelled: Option<CancellationCheck>,
    pub request_id: String,
    /// The transport-derived peer address, never read from client headers.
    pub client_id: String,
    /// Encoded bytes all of this request's images may read; the server sets
    /// [`request_image_budget_bytes`] of its body limit (Gufo #2021).
    pub image_budget_bytes: usize,
}

impl Default for HttpRequest {
    fn default() -> Self {
        Self {
            method: String::new(),
            path: String::new(),
            query: String::new(),
            body: Vec::new(),
            headers: Vec::new(),
            is_cancelled: None,
            request_id: String::new(),
            client_id: String::new(),
            image_budget_bytes: MAX_ENCODED_IMAGE_BYTES,
        }
    }
}

/// Encoded bytes all images of one request may read under a request body
/// limit of `max_body_bytes` (`RequestImageBudgetBytes`): what the body can
/// carry as base64, and at least [`MAX_ENCODED_IMAGE_BYTES`], which also
/// bounds each image.
pub const fn request_image_budget_bytes(max_body_bytes: usize) -> usize {
    let carried = max_body_bytes / 4 * 3;
    if carried > MAX_ENCODED_IMAGE_BYTES { carried } else { MAX_ENCODED_IMAGE_BYTES }
}

impl HttpRequest {
    /// The URL-decoded value of the first query parameter named `key`,
    /// empty if absent; bytes that are not UTF-8 become U+FFFD.
    pub fn query_param(&self, key: &str) -> String {
        match gufo_http::request::query_param(self.query.as_bytes(), key.as_bytes()) {
            gufo_http::request::Lookup::Found(value) => {
                String::from_utf8_lossy(&value).into_owned()
            }
            gufo_http::request::Lookup::Missing | gufo_http::request::Lookup::NoMemory => {
                String::new()
            }
        }
    }

    /// Case-insensitive header lookup, empty if absent.
    pub fn header(&self, name: &str) -> String {
        self.headers
            .iter()
            .find(|(header, _)| header.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.clone())
            .unwrap_or_default()
    }
}

/// Writes one piece of a streamed body; false once the client is gone.
pub type BodyWriter<'a> = dyn FnMut(&[u8]) -> bool + 'a;
/// Produces a streamed body on the connection thread after the head is
/// sent. An error ends the stream without its terminating chunk.
pub type StreamingBody = Box<dyn FnOnce(&mut BodyWriter<'_>) -> Result<()> + Send>;
/// Runs an upgraded WebSocket connection.
pub type WebSocketHandler = Box<dyn FnOnce(&WebSocket) + Send>;

/// What a streamed body reports for the request log.
#[derive(Debug, Clone, Default)]
pub struct StreamLog {
    pub details: String,
    /// Set on a stream error; the terminating chunk is then omitted unless
    /// the error reached the client in the stream's protocol.
    pub error_code: String,
    /// A terminal error event was written: a complete protocol response.
    pub error_event_sent: bool,
}

pub struct HttpResponse {
    pub status: u16,
    pub reason: String,
    pub body: Vec<u8>,
    pub headers: Vec<(String, String)>,
    pub streaming_body: Option<StreamingBody>,
    /// Text streams commit their headers on the first write, when
    /// generation starts or has queued for a bounded time, so a failure
    /// before that returns a real error status while keepalives still cover
    /// prefill and queue waits.
    pub defer_stream_headers: bool,
    pub log_details: String,
    pub stream_log: Option<Arc<Mutex<StreamLog>>>,
    pub websocket: Option<WebSocketHandler>,
}

impl Default for HttpResponse {
    fn default() -> Self {
        Self {
            status: 200,
            reason: "OK".into(),
            body: Vec::new(),
            headers: Vec::new(),
            streaming_body: None,
            defer_stream_headers: false,
            log_details: String::new(),
            stream_log: None,
            websocket: None,
        }
    }
}

impl HttpResponse {
    /// A response with `status`, `reason` and `body`.
    pub fn new(status: u16, reason: &str, body: impl Into<Vec<u8>>) -> Self {
        Self { status, reason: reason.into(), body: body.into(), ..Self::default() }
    }

    pub fn with_header(mut self, name: &str, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    pub fn has_header(&self, name: &str) -> bool {
        self.headers.iter().any(|(h, _)| h.eq_ignore_ascii_case(name))
    }
}

/// A route handler. It borrows nothing from the request beyond the call, so
/// streamed bodies own what they need (the backend is shared by `Arc`).
pub type Handler = Arc<
    dyn Fn(&HttpRequest, &Arc<dyn TextGenerationBackend>) -> Result<HttpResponse> + Send + Sync,
>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpServerOptions {
    pub max_request_body_bytes: usize,
    pub max_connections: usize,
    pub api_key: String,
    /// An SSE stream idle this long gets a `: ping` comment, so proxies and
    /// clients do not drop it during a long prefill; zero disables it.
    pub sse_heartbeat_interval: Duration,
    /// Where `/v1/responses` puts the raw reasoning.
    pub responses_reasoning_target: ResponsesReasoningTarget,
    /// Where the compatibility routes follow llama.cpp instead of Gufo.
    pub api_compat: ApiCompat,
    /// Reuse HTTP/1.1 connections for sequential requests. The CLI enables
    /// it; embedders that assume one request per socket keep the old
    /// behavior.
    pub keep_alive: bool,
    /// A reused connection waiting for its next request holds a worker for
    /// at most this long.
    pub keep_alive_idle_timeout: Duration,
    /// Bounds the requests one connection may serve, so a pooled client
    /// rotates sockets and idle clients cannot pin a worker indefinitely.
    pub max_requests_per_connection: usize,
}

impl Default for HttpServerOptions {
    fn default() -> Self {
        Self {
            max_request_body_bytes: 128 * 1024 * 1024,
            max_connections: 16,
            api_key: String::new(),
            sse_heartbeat_interval: Duration::from_secs(15),
            responses_reasoning_target: ResponsesReasoningTarget::default(),
            api_compat: ApiCompat::default(),
            keep_alive: false,
            keep_alive_idle_timeout: Duration::from_secs(5),
            max_requests_per_connection: 100,
        }
    }
}

/// Whether a comma-separated header value lists the lowercase token
/// (`HasToken`).
pub fn has_token(value: &str, token: &str) -> bool {
    gufo_http::request::has_token(value.as_bytes(), token.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_parameters() {
        let mut request = HttpRequest {
            query: "notafter=wrong&note=after=wrong&after=right+value%26x".into(),
            ..HttpRequest::default()
        };
        assert_eq!(request.query_param("after"), "right value&x");
        request.query = "notafter=wrong&note=after=wrong".into();
        assert!(request.query_param("after").is_empty());
        request.query = "%61fter=encoded&broken=%xz&empty".into();
        assert_eq!(request.query_param("after"), "encoded");
        assert_eq!(request.query_param("broken"), "%xz");
        assert!(request.query_param("empty").is_empty());
    }
}
