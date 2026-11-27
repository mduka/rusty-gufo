//! Listening addresses, reading a request, serving one connection, and the
//! responder that answers while the model loads.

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
    pub(super) stopped: Arc<AtomicBool>,
    pub(super) worker: Option<JoinHandle<()>>,
    stage: LoadStage,
}

/// The load stage a [`LoadingResponder`] reports: progress and message,
/// shared with its thread.
#[derive(Clone)]
pub struct LoadStage(Arc<Mutex<(f64, String)>>);

impl Default for LoadStage {
    fn default() -> Self {
        Self(Arc::new(Mutex::new((0.0, "Loading model".into()))))
    }
}

impl LoadStage {
    /// Reports a stage in later replies (`SetProgress`). `progress` is
    /// clamped to [0, 1]; NaN, which would serialise as invalid JSON, reads
    /// as 0.
    pub fn set(&self, progress: f64, message: &str) {
        let progress = if progress.is_nan() {
            0.0
        } else {
            progress.clamp(0.0, 1.0)
        };
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = (progress, message.to_owned());
    }

    /// The loading reply with the current stage (`Reply`).
    fn reply(&self) -> Vec<u8> {
        let (progress, message) = self
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let body = Value::object()
            .with(
                "error",
                Value::object()
                    .with("message", "Loading model")
                    .with("type", "unavailable_error")
                    .with("code", "loading"),
            )
            .with("progress", progress)
            .with("message", message);
        build_response(
            &HttpResponse::new(503, "Service Unavailable", dump(&body))
                .with_header("Retry-After", "1"),
            false,
        )
    }
}

impl LoadingResponder {
    pub fn start(host: &str, port: i32) -> Self {
        let stopped = Arc::new(AtomicBool::new(false));
        let address = u16::try_from(port)
            .ok()
            .filter(|&port| port != 0)
            .and_then(|port| parse_listen_address(host, port));
        let listener = match address.map(|address| bind_listener(&address)) {
            Some(Ok(listener)) => listener,
            Some(Err(step)) => {
                logging::debug(
                    "server",
                    &format!(
                        "event=loading_listener_unavailable host={host} port={port} step={step}"
                    ),
                );
                return Self {
                    stopped,
                    worker: None,
                    stage: LoadStage::default(),
                };
            }
            None => {
                return Self {
                    stopped,
                    worker: None,
                    stage: LoadStage::default(),
                };
            }
        };
        let flag = stopped.clone();
        let stage = LoadStage::default();
        let reported = stage.clone();
        let worker = std::thread::Builder::new()
            .name("gufo-loading".into())
            .spawn(move || serve_loading(&listener, &flag, &reported))
            .ok();
        Self {
            stopped,
            worker,
            stage,
        }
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
        self.worker.is_some()
    }

    /// Stops answering and releases the port, within one poll interval plus
    /// the bounded waits for a request that is still arriving and for the
    /// answered client to close.
    pub fn stop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Drop for LoadingResponder {
    fn drop(&mut self) {
        self.stop();
    }
}

/// One read from `client` into `into` (when given); false once `deadline`
/// passes, the client closes or `stopped` is set.
fn receive_until(
    client: &mut TcpStream,
    stopped: &AtomicBool,
    deadline: Instant,
    into: Option<&mut Vec<u8>>,
) -> bool {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if stopped.load(Ordering::Acquire)
        || remaining.is_zero()
        || client.set_read_timeout(Some(remaining)).is_err()
    {
        return false;
    }
    let mut buffer = [0u8; 4096];
    match client.read(&mut buffer) {
        Ok(0) | Err(_) => false,
        Ok(count) => {
            if let Some(into) = into {
                into.extend_from_slice(&buffer[..count]);
            }
            true
        }
    }
}

/// The loading responder's accept loop: one connection at a time is enough
/// for probes. It reads the request head before replying, and after
/// replying reads what the client still sends (a request body) until it
/// closes: closing with unread data resets the connection, and the client
/// can lose the reply. Both waits are bounded: a client that connects and
/// sends nothing must not delay `stop`.
pub(super) fn serve_loading(listener: &TcpListener, stopped: &AtomicBool, stage: &LoadStage) {
    const REQUEST_WAIT: Duration = Duration::from_millis(500);
    while !stopped.load(Ordering::Acquire) {
        let mut fds = [PollFd::new(listener, PollFlags::IN)];
        let timeout = rustix::event::Timespec {
            tv_sec: 0,
            tv_nsec: 100_000_000,
        };
        if !matches!(rustix::event::poll(&mut fds, Some(&timeout)), Ok(1..)) {
            continue;
        }
        let Ok((mut client, _)) = listener.accept() else {
            continue;
        };
        let head_deadline = Instant::now() + REQUEST_WAIT;
        let mut head = Vec::new();
        while !head_ended(&head)
            && head.len() < 8192
            && receive_until(&mut client, stopped, head_deadline, Some(&mut head))
        {}
        let _ = client.write_all(&stage.reply());
        let _ = client.shutdown(Shutdown::Write);
        let drain_deadline = Instant::now() + REQUEST_WAIT;
        while receive_until(&mut client, stopped, drain_deadline, None) {}
    }
}

/// Whether an empty line ends a request head in `buffer`: CRLF CRLF, or a
/// bare LF on either line, as `gufo_http::request::parse_head` finds it.
fn head_ended(buffer: &[u8]) -> bool {
    buffer
        .windows(2)
        .any(|pair| pair == b"\n\n" || pair == b"\n\r")
}

/// A numeric listen address (upstream `ParseListenAddress`), so the
/// listener never depends on name resolution: IPv4 strictly, without
/// shorthand such as `127.1`, or IPv6 with an optional `%scope` (interface
/// name or index) for link-local addresses.
pub fn parse_listen_address(host: &str, port: u16) -> Option<SocketAddr> {
    if let Ok(address) = host.parse::<Ipv4Addr>() {
        return Some(SocketAddr::V4(SocketAddrV4::new(address, port)));
    }
    let (address, scope) = match host.split_once('%') {
        Some((address, scope)) => (address, Some(scope)),
        None => (host, None),
    };
    let address: Ipv6Addr = address.parse().ok()?;
    let scope_id = match scope {
        None => 0,
        Some(scope) => scope.parse().ok().or_else(|| interface_index(scope))?,
    };
    Some(SocketAddr::V6(SocketAddrV6::new(
        address, port, 0, scope_id,
    )))
}

/// Whether `host` is an address [`HttpServer::start`] can listen on
/// (`IsListenAddress`).
pub fn is_listen_address(host: &str) -> bool {
    parse_listen_address(host, 0).is_some()
}

/// The index of network interface `name`, from sysfs.
pub(super) fn interface_index(name: &str) -> Option<u32> {
    if name.is_empty() || name.contains('/') || name.starts_with('.') {
        return None;
    }
    std::fs::read_to_string(format!("/sys/class/net/{name}/ifindex"))
        .ok()?
        .trim()
        .parse()
        .ok()
}

/// `host` as the host part of a URL: IPv6 in brackets.
pub(super) fn url_host(host: &str) -> std::borrow::Cow<'_, str> {
    if host.contains(':') {
        format!("[{host}]").into()
    } else {
        host.into()
    }
}

/// A peer's client ID, which keys per-client scheduling: one client keeps
/// one ID whichever listener it reaches, so an IPv4 peer of a dual-stack
/// `::` listener, `::ffff:a.b.c.d`, is `a.b.c.d` (upstream `PeerAddress`).
pub(super) fn client_address(peer: IpAddr) -> String {
    match peer {
        IpAddr::V4(address) => address.to_string(),
        IpAddr::V6(address) => match address.to_ipv4_mapped() {
            Some(address) => address.to_string(),
            None => address.to_string(),
        },
    }
}

/// What reading the request produced.
pub(super) enum Parsed {
    Complete,
    /// The connection ended or timed out before any byte of a request: it
    /// closes quietly instead of answering 400 to nobody.
    Idle,
    Malformed,
    /// More than [`MAXIMUM_FIELDS`] header fields (431, as llama-server).
    TooManyFields,
    TooLarge,
    /// The header field slots could not be allocated (500, as C++).
    NoMemory,
}

/// Reads and parses one request into `request`: the head per RFC 9112 by
/// httparse, then the body its Content-Length declares. `pending` holds the
/// bytes a previous request read past its own, which already belong to this
/// one; on return it holds what this request read past its body (a
/// pipelined next request).
pub(super) fn read_request(
    shared: &Shared,
    stream: &mut TcpStream,
    request: &mut HttpRequest,
    http11: &mut bool,
    pending: &mut Vec<u8>,
) -> Parsed {
    let mut buffer: Vec<u8> = std::mem::take(pending);
    let mut chunk = vec![0u8; 64 * 1024];
    let mut known_partial = 0;
    let (len, content_length, expect_continue) = loop {
        // A pipelined request already read with the previous body needs no
        // new read before parsing.
        if !buffer.is_empty() {
            match parse_head(&buffer, known_partial) {
                HeadParse::Partial => known_partial = buffer.len(),
                HeadParse::Malformed => return Parsed::Malformed,
                HeadParse::TooManyFields => return Parsed::TooManyFields,
                HeadParse::NoMemory => return Parsed::NoMemory,
                HeadParse::Complete(head) => {
                    request.method = head.method.to_owned();
                    request.path = head.path.to_owned();
                    request.query = head.query.to_owned();
                    request.headers = head
                        .headers
                        .iter()
                        .map(|field| {
                            (
                                field.name.to_owned(),
                                String::from_utf8_lossy(field.value).into_owned(),
                            )
                        })
                        .collect();
                    *http11 = head.http11;
                    break (head.len, head.content_length, head.expect_continue);
                }
            }
        }
        match stream.read(&mut chunk) {
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Ok(0) | Err(_) if buffer.is_empty() => return Parsed::Idle,
            Ok(0) | Err(_) => return Parsed::Malformed,
            Ok(count) => buffer.extend_from_slice(&chunk[..count]),
        }
        if buffer.len() > MAX_HEADER_BYTES {
            return Parsed::Malformed;
        }
    };
    // The head is in: the body and the response get the request timeout,
    // not a kept-alive connection's idle one.
    let _ = stream.set_read_timeout(Some(SOCKET_TIMEOUT));
    let mut body = buffer.split_off(len);
    let Some(content_length) = content_length.and_then(|length| usize::try_from(length).ok())
    else {
        return Parsed::Malformed;
    };
    let remaining = content_length.saturating_sub(body.len());
    if content_length > shared.options.max_request_body_bytes {
        return Parsed::TooLarge;
    }
    if content_length > 0 {
        if remaining > 0 {
            // RFC 9110 10.1.1: a client that sends `Expect: 100-continue`
            // (curl does for bodies over 1 MiB) waits for the interim
            // response before the body; HTTP/1.0 expectations are ignored.
            if *http11
                && expect_continue
                && stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").is_err()
            {
                return Parsed::Malformed;
            }
            let start = body.len();
            body.resize(start + remaining, 0);
            if stream.read_exact(&mut body[start..]).is_err() {
                return Parsed::Malformed;
            }
        }
        // Bytes past Content-Length belong to the next pipelined request.
        *pending = body.split_off(content_length);
    } else if !is_websocket_upgrade(request) {
        // Everything after the head is the next pipelined request; an
        // upgrade keeps its trailing bytes for the WebSocket.
        *pending = std::mem::take(&mut body);
    }
    request.body = body;
    Parsed::Complete
}

/// A streamed body's connection, shared with the SSE heartbeat.
pub(super) struct StreamLink<'a> {
    pub(super) stream: &'a mut TcpStream,
    pub(super) chunked: bool,
    pub(super) connected: bool,
    pub(super) last_write: Instant,
    pub(super) finished: bool,
    /// Deferred response headers, sent with the first write, empty or not.
    pub(super) head: Option<Vec<u8>>,
}

impl StreamLink<'_> {
    pub(super) fn send(&mut self, piece: &[u8]) -> bool {
        if !self.connected {
            return false;
        }
        self.connected = match self.head.take() {
            // The headers and the first piece travel in one send.
            Some(head) if self.chunked => send_chunk(self.stream, &head, piece),
            Some(mut first) => {
                first.extend_from_slice(piece);
                send_all(self.stream, &first)
            }
            None if self.chunked => send_chunk(self.stream, &[], piece),
            None => send_all(self.stream, piece),
        };
        if self.connected && !piece.is_empty() {
            self.last_write = Instant::now();
        }
        self.connected
    }
}

pub(super) fn is_event_stream(response: &HttpResponse) -> bool {
    response.headers.iter().any(|(name, value)| {
        name.eq_ignore_ascii_case("content-type")
            && value.to_ascii_lowercase().starts_with("text/event-stream")
    })
}

pub(super) fn handle_connection(shared: &Shared, stream: TcpStream, state: &ConnectionState) {
    serve_connection(shared, stream, state);
    // Act on a failure this connection found now, not at the next poll.
    fatal_failure(shared);
}

/// Serves the requests of one connection: one, or with keep-alive the
/// sequential (and pipelined) requests a client sends until it closes, an
/// answer says close, the idle timeout passes or the listener evicts the
/// parked connection.
pub(super) fn serve_connection(shared: &Shared, mut stream: TcpStream, state: &ConnectionState) {
    let _ = stream.set_read_timeout(Some(SOCKET_TIMEOUT));
    let _ = stream.set_write_timeout(Some(SOCKET_TIMEOUT));
    // SSE events are small writes, and the WebSocket path disables Nagle
    // for the same reason: waiting for a delayed acknowledgement turns token
    // arrivals into 40 ms bursts on some clients.
    let _ = stream.set_nodelay(true);
    let mut connection = Connection {
        pending: Vec::new(),
        served: 0,
        was_parked: false,
    };
    loop {
        if connection.served > 0 {
            let idle = shared
                .options
                .keep_alive_idle_timeout
                .max(Duration::from_millis(1));
            let _ = stream.set_read_timeout(Some(idle));
        }
        if !serve_request(shared, &mut stream, state, &mut connection) {
            break;
        }
        connection.served += 1;
    }
}

/// What one connection carries from request to request.
struct Connection {
    /// Bytes a previous request read past its body, which already belong
    /// to the next request on a reused connection.
    pending: Vec<u8>,
    /// Requests answered on this connection.
    served: usize,
    /// The previous response parked this connection: a parked flag cleared
    /// by someone else then means the listener evicted it.
    was_parked: bool,
}

/// Serves one request; true when the connection stays open for another.
fn serve_request(
    shared: &Shared,
    stream: &mut TcpStream,
    state: &ConnectionState,
    connection: &mut Connection,
) -> bool {
    let start = Instant::now();
    let elapsed_ms = || start.elapsed().as_secs_f64() * 1e3;
    let mut request = HttpRequest {
        client_id: match stream.peer_addr() {
            Ok(peer) => client_address(peer.ip()),
            Err(_) => "anonymous".into(),
        },
        request_id: format!(
            "r{}",
            shared.next_request.fetch_add(1, Ordering::Relaxed) + 1
        ),
        ..HttpRequest::default()
    };
    let mut http11 = false;
    let parsed = read_request(
        shared,
        stream,
        &mut request,
        &mut http11,
        &mut connection.pending,
    );
    let mut idle_close = matches!(parsed, Parsed::Idle);
    if connection.served > 0 {
        // Leave the parked state under the lock the listener evicts with,
        // so an evicted connection never serves the request it raced in,
        // and a served one is counted again before it does any work.
        let _workers = lock(&shared.workers);
        if connection.was_parked && !state.parked.load(Ordering::Acquire) {
            idle_close = true;
        } else {
            state.parked.store(false, Ordering::Release);
            if !idle_close {
                state.response_sent.store(false, Ordering::Release);
            }
        }
    }
    if idle_close {
        return false;
    }
    let complete = matches!(parsed, Parsed::Complete);
    if complete && let Ok(peer) = stream.try_clone() {
        let check: CancellationCheck = Arc::new(move || is_peer_disconnected(&peer));
        request.is_cancelled = Some(check);
    }
    // HTTP/1.1 keeps the connection unless it says close; HTTP/1.0 only when
    // it asks for keep-alive. A framing failure may leave unread bytes on
    // the socket, so it closes.
    let connection_header = request.header("connection");
    let keep_request = complete
        && shared.options.keep_alive
        && if http11 {
            !has_token(&connection_header, "close")
        } else {
            has_token(&connection_header, "keep-alive")
        };
    // An upgrade request keeps its trailing bytes for the WebSocket, so a
    // route that declines the upgrade cannot hand them to a next request.
    let upgrade_request = complete && is_websocket_upgrade(&request);
    // Successful health, metrics and video status polling stay quiet at the
    // default level; debug shows them, to tell whether anything arrives.
    let log_request = matches!(request.method.as_str(), "POST" | "DELETE")
        || request.path == "/v1/models"
        || request.path.ends_with("/content")
        || request.path == "/v1/realtime"
        || request.path == "/v1/audio/speech/stream";
    let request_level = if log_request {
        LogLevel::Info
    } else {
        LogLevel::Debug
    };
    if complete && logging::enabled(request_level) {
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
    let outcome = match parsed {
        Parsed::TooLarge => Ok(err(
            413,
            "Payload Too Large",
            "request body is too large",
            "invalid_request_error",
            "payload_too_large",
        )),
        Parsed::Malformed | Parsed::Idle => Ok(err(
            400,
            "Bad Request",
            "malformed request",
            "invalid_request_error",
            "bad_request",
        )),
        Parsed::TooManyFields => Ok(err(
            431,
            "Request Header Fields Too Large",
            &format!("request has more than {MAXIMUM_FIELDS} header fields"),
            "invalid_request_error",
            "request_header_fields_too_large",
        )),
        Parsed::NoMemory => Err(Error::runtime("Rust HTTP request parser failed internally")),
        Parsed::Complete if request.method == "OPTIONS" => {
            Ok(HttpResponse::new(204, "No Content", Vec::new()))
        }
        Parsed::Complete => catch_unwind(AssertUnwindSafe(|| handle_request(shared, &request)))
            .unwrap_or_else(|_| Err(Error::runtime("unknown server error"))),
    };
    let mut response = match outcome {
        Ok(response) => response,
        Err(error) => {
            fail(stream, &request, &error, false, 0, elapsed_ms());
            state.response_sent.store(true, Ordering::Release);
            return false;
        }
    };
    response
        .headers
        .push(("X-Request-ID".into(), request.request_id.clone()));
    let status = response.status;
    // A HEAD response carries no body, so a streamed one cannot be framed
    // for reuse. The response that reaches the request limit says close, so
    // a pooled client does not send a request the server already decided to
    // drop.
    let head_request = request.method == "HEAD";
    let mut keep_alive = keep_request
        && response.websocket.is_none()
        && !upgrade_request
        && !(head_request && response.streaming_body.is_some())
        && connection.served + 1 < shared.options.max_requests_per_connection;
    let mut response_started = false;
    let mut connected: bool;
    if let Some(handler) = response.websocket.take() {
        connected = send_all(stream, &build_response_head(&response, None, false));
        if connected
            && let Ok(socket_stream) = stream.try_clone()
            && let Ok(socket) = WebSocket::new(socket_stream, std::mem::take(&mut request.body))
        {
            handler(&socket);
        }
    } else if let Some(body) = response.streaming_body.take() {
        let chunked = http11 && !response.has_header("content-length");
        // Without chunked framing only the connection close marks the end.
        keep_alive = keep_alive && chunked;
        if chunked {
            response
                .headers
                .push(("Transfer-Encoding".into(), "chunked".into()));
        }
        // Text streams commit their headers when generation starts, so an
        // earlier failure still answers with a real status.
        let head = build_response_head(&response, None, keep_alive);
        let deferred = response.defer_stream_headers;
        connected = deferred || send_all(stream, &head);
        if connected {
            let heartbeat = Some(shared.options.sse_heartbeat_interval)
                .filter(|interval| !interval.is_zero() && is_event_stream(&response));
            let link = Mutex::new(StreamLink {
                stream: &mut *stream,
                chunked,
                connected,
                last_write: Instant::now(),
                finished: false,
                head: deferred.then_some(head),
            });
            let finished = Condvar::new();
            let streamed = std::thread::scope(|scope| {
                if let Some(interval) = heartbeat {
                    let (link, finished) = (&link, &finished);
                    scope.spawn(move || {
                        let mut link = lock(link);
                        while !link.finished && link.connected {
                            // Heartbeats start once the headers commit.
                            if link.head.is_some() {
                                link = finished.wait(link).unwrap_or_else(|e| e.into_inner());
                                continue;
                            }
                            // Writes only move the deadline; they need not
                            // wake this thread for every generated token.
                            let deadline = link.last_write + interval;
                            let now = Instant::now();
                            if now < deadline {
                                link = finished
                                    .wait_timeout(link, deadline - now)
                                    .map_or_else(|e| e.into_inner().0, |(link, _)| link);
                                continue;
                            }
                            // An SSE comment carries bytes without changing
                            // the API event stream.
                            link.send(b": ping\n\n");
                        }
                    });
                }
                let mut writer = |piece: &[u8]| {
                    let mut link = lock(&link);
                    let committing = link.head.is_some();
                    let sent = link.send(piece);
                    if committing {
                        finished.notify_all();
                    }
                    sent
                };
                let streamed = catch_unwind(AssertUnwindSafe(|| body(&mut writer)))
                    .unwrap_or_else(|_| Err(Error::runtime("unknown server error")));
                lock(&link).finished = true;
                finished.notify_all();
                streamed
            });
            let link = link.into_inner().unwrap_or_else(|e| e.into_inner());
            let (started, pending_head) = (link.head.is_none(), link.head);
            connected = link.connected;
            if let Err(error) = streamed {
                fail(stream, &request, &error, started, status, elapsed_ms());
                state.response_sent.store(true, Ordering::Release);
                return false;
            }
            // A stream that ended without writing still commits a valid,
            // empty response.
            if let Some(head) = pending_head {
                connected = connected && send_all(stream, &head);
            }
            response_started = true;
            // An SSE error is a complete protocol response; a failed raw PCM
            // stream must stay incomplete, or it looks like shorter audio.
            let stream_failed = response.stream_log.as_ref().is_some_and(|log| {
                let log = lock(log);
                !log.error_code.is_empty() && !log.error_event_sent
            });
            let mut terminated = false;
            if connected && chunked && !stream_failed {
                connected = send_all(stream, b"0\r\n\r\n");
                terminated = connected;
            }
            // An unterminated body ends only when the connection closes, so
            // a reused connection would leave the client waiting for the
            // idle timeout before it sees the failure.
            keep_alive = keep_alive && terminated;
        }
    } else {
        // HEAD gets the headers, the body's Content-Length included, but
        // never the body: on a reused connection those bytes would read as
        // the start of the next response.
        let payload = if head_request {
            build_response_head(
                &response,
                (!bodiless_status(status)).then_some(response.body.len()),
                keep_alive,
            )
        } else {
            build_response(&response, keep_alive)
        };
        response_started = true;
        connected = send_all(stream, &payload);
    }
    // The response is on the wire. Mark it before logging, which can block
    // this thread while another connection waits for a slot. A connection
    // kept for another request is parked from here: it holds no request, so
    // it does not count toward the limit, and the listener may close it to
    // admit a new client. A pipelined request already read is not idle: it
    // stays counted as serving and is never evicted.
    let continues = connected && response_started && keep_alive;
    {
        let _workers = lock(&shared.workers);
        connection.was_parked = continues && connection.pending.is_empty();
        if connection.was_parked {
            *lock(&state.parked_since) = Instant::now();
        }
        state.parked.store(connection.was_parked, Ordering::Release);
        state
            .response_sent
            .store(!continues || connection.was_parked, Ordering::Release);
    }
    let mut outcome = if connected {
        "completed"
    } else {
        "disconnected"
    };
    if let Some(log) = &response.stream_log {
        let log = lock(log);
        response.log_details = log.details.clone();
        if !log.error_code.is_empty() {
            outcome = "stream_error";
            response.log_details += &format!(" error_code={}", log.error_code);
        }
    }
    if response.status >= 400
        && let Ok(body) = json::parse(&response.body)
        && let Some(error) = body.find("error")
    {
        response.log_details += &format!(" error_code={}", error.member_str("code", ""));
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
    continues
}

/// A failure of the handler or of a started stream (a C++ exception at the
/// connection): logs it and, unless the response already started, answers
/// with the generation status or 500.
pub(super) fn fail(
    stream: &mut TcpStream,
    request: &HttpRequest,
    error: &Error,
    response_started: bool,
    started_status: u16,
    duration_ms: f64,
) {
    let message = if error.message().is_empty() {
        "generation failed"
    } else {
        error.message()
    };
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
                &format!(
                    "request={} event=server_exception reason={message}",
                    request.request_id
                ),
            );
            (
                err(
                    500,
                    "Internal Server Error",
                    message,
                    "internal_error",
                    "server_exception",
                ),
                "server_exception",
            )
        }
    };
    response = response.with_header("X-Request-ID", request.request_id.clone());
    logging::log_request(
        &request.request_id,
        &request.method,
        &request.path,
        if response_started {
            started_status
        } else {
            response.status
        },
        duration_ms,
        &format!("error_code={code}"),
        if response_started {
            "stream_error"
        } else {
            "failed"
        },
        LogLevel::Info,
    );
    if !response_started {
        let _ = send_all(stream, &build_response(&response, false));
    }
}
