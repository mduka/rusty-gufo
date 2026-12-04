//! The client of the OpenAI-compatible endpoint (`http_client.cpp`), over
//! `gufo-http-client`: JSON GET and POST requests below a base URL, with a
//! bearer token, no redirects, a 30 s connection timeout, a deadline for the
//! whole request (at most 30 s for a GET) and at most 64 MiB of response.
//! Each request opens its own connection, and the proxy comes from the
//! environment as curl reads it.

use std::time::{Duration, Instant};

use gufo_http_client::{Error, Hooks, Method, Request, fetch};

/// The largest response body; a longer one fails the transfer.
const MAXIMUM_RESPONSE_BYTES: u64 = 64 << 20;
/// The connection timeout, and the deadline of a GET (model discovery); a
/// POST waits for a whole non-streaming completion.
const CONNECT_AND_GET_TIMEOUT: Duration = Duration::from_secs(30);

/// The outcome of one request; `transport_code` names a failed transfer by
/// the client's code, such as "request_timeout".
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HttpResult {
    pub transport_ok: bool,
    pub status_code: u16,
    pub body: Vec<u8>,
    pub transport_code: &'static str,
    pub elapsed_ms: f64,
}

pub struct HttpClient {
    base_url: String,
    bearer_token: String,
    request_timeout: Duration,
}

impl HttpClient {
    /// The deadline of one request (`kRequestTimeout`).
    pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(30 * 60);

    /// A client of `base_url` (trailing slashes dropped); an empty
    /// `bearer_token` sends no `Authorization` header.
    pub fn new(base_url: &str, bearer_token: &str, request_timeout: Duration) -> Self {
        Self {
            base_url: normalize_base_url(base_url),
            bearer_token: bearer_token.to_owned(),
            request_timeout,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn get(&self, relative_path: &str) -> HttpResult {
        self.request(Method::Get, relative_path, "")
    }

    pub fn post_json(&self, relative_path: &str, body: &str) -> HttpResult {
        self.request(Method::Post, relative_path, body)
    }

    fn request(&self, method: Method, relative_path: &str, body: &str) -> HttpResult {
        let mut url = self.base_url.clone();
        if !relative_path.starts_with('/') {
            url.push('/');
        }
        url.push_str(relative_path);
        let post = method == Method::Post;
        let authorization = format!("Bearer {}", self.bearer_token);
        let mut headers: Vec<(&[u8], &[u8])> =
            vec![(b"User-Agent", b"gufo-eval/1"), (b"Accept", b"application/json")];
        if post {
            headers.push((b"Content-Type", b"application/json"));
        }
        if !self.bearer_token.is_empty() {
            headers.push((b"Authorization", authorization.as_bytes()));
        }
        // Non-streaming completions may remain silent while generating 16K
        // tokens. Bound the whole transfer, including a server that trickles
        // partial bytes.
        let timeout = if post {
            self.request_timeout
        } else {
            self.request_timeout.min(CONNECT_AND_GET_TIMEOUT)
        };
        let request = Request {
            method,
            url: &url,
            headers: &headers,
            body: body.as_bytes(),
            connect_timeout: CONNECT_AND_GET_TIMEOUT,
            total_timeout: Some(timeout),
            max_body_bytes: MAXIMUM_RESPONSE_BYTES,
            https_only: false,
            direct: false,
            max_redirects: 0,
            low_speed: None,
        };
        let mut result = HttpResult::default();
        let mut sink = |bytes: &[u8]| {
            result.body.extend_from_slice(bytes);
            Ok(())
        };
        let started = Instant::now();
        let fetched =
            fetch(&request, Hooks { head: None, body: &mut sink, allow: None, cancelled: None });
        result.elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        match fetched {
            Ok(status) => {
                result.transport_ok = true;
                result.status_code = status;
            }
            Err(error) => {
                result.body.clear();
                result.transport_code = transport_code(error);
            }
        }
        result
    }
}

/// The client's name of a failure; a stopped callback, which this sink
/// never asks for, is "internal_error" as in C++.
fn transport_code(error: Error) -> &'static str {
    match error {
        Error::Aborted => "internal_error",
        error => error.code().to_str().unwrap_or("internal_error"),
    }
}

/// `ValidateBaseUrl`.
pub fn validate_base_url(base_url: &str) -> Result<(), String> {
    let Some(scheme_end) = ["http://", "https://"]
        .iter()
        .find_map(|scheme| base_url.starts_with(scheme).then_some(scheme.len()))
    else {
        return Err("--base-url must use http:// or https://".into());
    };
    if base_url.contains('?') || base_url.contains('#') {
        return Err("--base-url must not contain a query or fragment".into());
    }
    let rest = &base_url[scheme_end..];
    let authority = &rest[..rest.find('/').unwrap_or(rest.len())];
    if authority.is_empty() {
        return Err("--base-url is missing a host".into());
    }
    if authority.contains('@') {
        return Err("--base-url must not embed credentials".into());
    }
    Ok(())
}

/// `NormalizeBaseUrl`: without trailing slashes.
pub fn normalize_base_url(base_url: &str) -> String {
    base_url.trim_end_matches('/').to_owned()
}
