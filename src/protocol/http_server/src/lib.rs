//! HTTP/1.1 transport and WebSocket upgrade driver built on `tokio` and
//! `hyper`: connection limits, keep-alive parking, request framing checks,
//! streamed and SSE responses, and WebSocket sessions, with handlers on
//! blocking threads.
//!
//! Gufo 0.42.0's `src/protocol/http_server` without its C ABI. Gufo's C++
//! handlers reach the transport through `extern "C"` callbacks and views of
//! raw pointers; here they are Rust closures and owned values, which changes
//! `HandlerCallback` and the request in connection.rs, `HeartbeatCallback` in
//! bridge.rs, `WsHandlerCallback` in websocket.rs and `DeviceLostCallback` and
//! `LivenessCallback` in listener.rs. platform.rs drops `ignore_sigpipe` (Rust's runtime already
//! ignores SIGPIPE), reads interface indexes from sysfs instead of calling
//! `if_nametoindex`, and has no Windows branch. Periodic wakeups cost GPU
//! clock on Strix Halo, so websocket.rs sleeps until the idle deadline where
//! Gufo wakes every 500 ms, and listener.rs polls the device-loss hook from
//! its own thread with a 100 ms timed wait where Gufo's tokio interval also
//! wakes the runtime's workers on every tick. The rest is verbatim; this
//! file's functions mirror the C ABI's.

#![forbid(unsafe_code)]

mod bridge;
mod connection;
mod forwarded;
mod listener;
mod loading;
mod platform;
mod websocket;

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http::{HeaderName, HeaderValue};

pub use bridge::{GufoHttpCancel, GufoHttpResponder, GufoHttpStream};
pub use connection::LIVENESS_REPLY_MAX;
pub use listener::GufoHttpServer;
pub use loading::GufoLoadingResponder;
pub use websocket::GufoWsSession;

use bridge::HeartbeatCallback;
use connection::{ConnectionOptions, HandlerCallback};
use listener::{DeviceLostCallback, LivenessCallback};
use websocket::WsHandlerCallback;

/// One request as the transport hands it to the handler (Gufo's
/// `GufoHttpRequestView`, owned).
pub struct GufoHttpRequest {
    pub method: String,
    /// The target without its query.
    pub path: String,
    /// The raw query without the leading `?`.
    pub query: String,
    /// The whole body; empty for a refused request or an upgrade.
    pub body: Bytes,
    /// Header names in lower case, values as received.
    pub headers: Vec<(String, Vec<u8>)>,
    /// The client's address, an IPv4-mapped IPv6 one as IPv4: the peer's, or
    /// behind a loopback proxy the rightmost non-loopback `X-Forwarded-For`
    /// entry (`forwarded.rs`).
    pub client_addr: String,
    pub http11: bool,
    /// Set once the client is gone or the server stops; the transport and
    /// every observer own a reference.
    pub cancel: Arc<GufoHttpCancel>,
    /// The status the transport refuses the request with (400, 413, 431 or
    /// 500) before its handler runs; the handler still answers it.
    pub rejection: Option<u16>,
}

/// Answers one request on a blocking thread. It must respond through the
/// responder; one that does not gets a 500.
pub type GufoHttpHandler = Box<dyn Fn(GufoHttpRequest, &mut GufoHttpResponder) + Send + Sync>;

/// Runs an upgraded WebSocket session on the handler's thread.
pub type GufoWsHandler = Box<dyn FnOnce(&mut GufoWsSession) + Send>;

/// Receives the bytes of each SSE heartbeat (for `--trace`).
pub type GufoHttpBytesSink = Box<dyn Fn(&[u8]) + Send>;

/// Writes a whole health answer - status line, headers and body - into the
/// transport's buffer and returns its byte count, or 0 having written nothing.
/// The count is a length rather than a code, so 0 is the only way to say "no
/// answer"; see `GufoHttpServerConfig::liveness`.
pub type GufoHttpLivenessFn = Box<dyn Fn(&mut [u8]) -> usize + Send + Sync>;

pub struct GufoHttpServerConfig {
    pub host: String,
    pub port: i32,
    pub max_request_body_bytes: usize,
    pub max_connections: usize,
    /// Zero sends no heartbeats.
    pub sse_heartbeat_interval: Duration,
    pub keep_alive: bool,
    /// Zero keeps parked connections without a limit.
    pub keep_alive_idle_timeout: Duration,
    pub max_requests_per_connection: usize,
    pub handler: GufoHttpHandler,
    /// Polled every 100 ms by the accept loop; true once the device is lost.
    pub device_lost: Option<Box<dyn Fn() -> bool + Send + Sync>>,
    /// Answers a health poll that arrives with the connection budget spent,
    /// where no request slot exists to dispatch through; it is handed
    /// [`LIVENESS_REPLY_MAX`] bytes. Absent is not the same as unanswered -
    /// with no callback the transport keeps its ordinary refusal
    /// byte-identical.
    pub liveness: Option<GufoHttpLivenessFn>,
}

/// Converts response headers, skipping names or values HTTP cannot carry.
fn collect_headers(headers: &[(String, String)]) -> Vec<(HeaderName, HeaderValue)> {
    headers
        .iter()
        .filter_map(|(name, value)| {
            Some((
                HeaderName::from_bytes(name.as_bytes()).ok()?,
                HeaderValue::from_bytes(value.as_bytes()).ok()?,
            ))
        })
        .collect()
}

/// Whether `host` is a numeric address the server can listen on.
pub fn is_listen_address(host: &str) -> bool {
    platform::parse_listen_address(host, 0).is_some()
}

/// Binds the listener and starts the runtime; `server_run` then serves.
pub fn server_start(config: GufoHttpServerConfig) -> Result<GufoHttpServer, String> {
    let options = ConnectionOptions {
        max_request_body_bytes: config.max_request_body_bytes,
        max_connections: config.max_connections.max(1),
        sse_heartbeat_interval: config.sse_heartbeat_interval,
        keep_alive: config.keep_alive,
        keep_alive_idle_timeout: config.keep_alive_idle_timeout,
        max_requests_per_connection: config.max_requests_per_connection.max(1),
        handler: Arc::new(HandlerCallback(config.handler)),
    };
    let device_lost = config.device_lost.map(DeviceLostCallback);
    let liveness = config.liveness.map(LivenessCallback);
    GufoHttpServer::start(&config.host, config.port, options, device_lost, liveness)
}

/// The bound port, the chosen one for port 0.
pub fn server_port(server: &GufoHttpServer) -> u16 {
    server.port()
}

/// Serves until `server_stop`, then returns once every connection and the
/// handlers it started have finished.
pub fn server_run(server: &GufoHttpServer) -> Result<(), String> {
    server.run()
}

/// Closes the listener and every connection; safe from any thread.
pub fn server_stop(server: &GufoHttpServer) {
    server.stop();
}

pub fn cancel_is_cancelled(cancel: &GufoHttpCancel) -> bool {
    cancel.is_cancelled()
}

/// Sends a whole response. False when the responder already answered or the
/// connection is gone.
pub fn respond_buffered(
    responder: &mut GufoHttpResponder,
    status: u16,
    headers: &[(String, String)],
    body: impl Into<Bytes>,
) -> bool {
    responder.respond_buffered(status, collect_headers(headers), body.into())
}

/// Starts a streamed response. With `defer_headers` the head waits for the
/// first write, or for `stream_end`, so a failure before either can still be
/// answered with `respond_buffered` after `stream_abort_deferred`.
pub fn respond_stream_begin(
    responder: &mut GufoHttpResponder,
    status: u16,
    headers: &[(String, String)],
    is_sse: bool,
    defer_headers: bool,
    on_heartbeat: Option<GufoHttpBytesSink>,
) -> Option<GufoHttpStream> {
    responder.respond_stream_begin(
        status,
        collect_headers(headers),
        is_sse,
        defer_headers,
        HeartbeatCallback::new(on_heartbeat),
    )
}

/// Writes one piece of the body; false once the client is gone.
pub fn stream_write(stream: &mut GufoHttpStream, data: &[u8]) -> bool {
    stream.write(data)
}

/// Ends the body: `complete` writes the terminating chunk, otherwise the
/// response stays unterminated. True when the client got it all.
pub fn stream_end(stream: GufoHttpStream, complete: bool) -> bool {
    stream.finish(complete)
}

/// Drops a deferred stream that never sent its head, handing the response
/// back to `responder`.
pub fn stream_abort_deferred(stream: GufoHttpStream, responder: &mut GufoHttpResponder) {
    stream.abort_deferred(responder);
}

/// Sends the upgrade response and runs `handler` on this thread with the
/// session; returns once the session has ended.
pub fn respond_websocket(
    responder: &mut GufoHttpResponder,
    status: u16,
    headers: &[(String, String)],
    handler: GufoWsHandler,
) -> bool {
    responder.respond_websocket(status, collect_headers(headers), WsHandlerCallback::new(handler))
}

/// The next client message; `None` once the session closed.
pub fn ws_session_receive(session: &GufoWsSession) -> Option<Vec<u8>> {
    session.receive()
}

pub fn ws_session_send_text(session: &GufoWsSession, data: &[u8]) -> bool {
    session.send_text(data)
}

pub fn ws_session_send_binary(session: &GufoWsSession, data: &[u8]) -> bool {
    session.send_binary(data)
}

/// Sends a close frame with `code` unless the session already closed.
pub fn ws_session_close(session: &GufoWsSession, code: u16) {
    session.close(code);
}

pub fn ws_session_is_closed(session: &GufoWsSession) -> bool {
    session.is_closed()
}

/// Answers every request with 503 "Loading model" while a model loads;
/// `None` when the address cannot be bound or for port 0.
pub fn loading_responder_start(host: &str, port: i32) -> Option<GufoLoadingResponder> {
    GufoLoadingResponder::start(host, port)
}

/// Reports a load stage in later replies; an empty message keeps the last.
pub fn loading_responder_set_progress(
    responder: &GufoLoadingResponder,
    progress: f64,
    message: &str,
) {
    responder.set_progress(progress, message);
}

/// Stops answering and releases the port.
pub fn loading_responder_stop(responder: &GufoLoadingResponder) {
    responder.stop();
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use http::{Request, Response, StatusCode};
    use http_body_util::Empty;
    use hyper::body::Incoming;
    use hyper::server::conn::http1;
    use hyper::service::service_fn;
    use hyper_util::rt::TokioIo;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::runtime::Handle;
    use tokio::sync::watch;

    use super::*;

    async fn read_exact(stream: &mut TcpStream, len: usize) -> Vec<u8> {
        let mut buffer = vec![0u8; len];
        stream.read_exact(&mut buffer).await.expect("read");
        buffer
    }

    // The reader sleeps until the idle deadline instead of polling: a client
    // that only listens to streamed output stays connected well past the
    // limit, and once the server falls silent the session closes with 1001
    // one limit after its last frame.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn listening_client_outlives_the_idle_limit() {
        const IDLE: Duration = Duration::from_millis(300);
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let address = listener.local_addr().expect("address");
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.expect("accept");
            let service = service_fn(move |mut req: Request<Incoming>| {
                let on_upgrade = hyper::upgrade::on(&mut req);
                let shutdown = shutdown_rx.clone();
                let runtime = Handle::current();
                tokio::task::spawn_blocking(move || {
                    let upgraded = runtime.block_on(on_upgrade).expect("upgrade");
                    let handler = WsHandlerCallback::new(Box::new(|session| {
                        for _ in 0..24 {
                            assert!(session.send_binary(b"audio"));
                            std::thread::sleep(Duration::from_millis(50));
                        }
                        while session.receive().is_some() {}
                    }));
                    websocket::run_websocket_session(upgraded, &runtime, shutdown, handler, IDLE);
                });
                async {
                    Response::builder()
                        .status(StatusCode::SWITCHING_PROTOCOLS)
                        .header(http::header::UPGRADE, "websocket")
                        .header(http::header::CONNECTION, "Upgrade")
                        .body(Empty::<Bytes>::new())
                }
            });
            let _ = http1::Builder::new()
                .serve_connection(TokioIo::new(stream), service)
                .with_upgrades()
                .await;
        });

        let mut client = TcpStream::connect(address).await.expect("connect");
        client
            .write_all(
                b"GET / HTTP/1.1\r\nHost: test\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n",
            )
            .await
            .expect("write");
        let mut head = Vec::new();
        while !head.ends_with(b"\r\n\r\n") {
            head.extend(read_exact(&mut client, 1).await);
        }
        assert!(head.starts_with(b"HTTP/1.1 101"));
        let started = Instant::now();
        for _ in 0..24 {
            assert_eq!(read_exact(&mut client, 7).await, b"\x82\x05audio");
        }
        let last_frame = Instant::now();
        assert!(last_frame - started > IDLE * 3);
        assert_eq!(read_exact(&mut client, 4).await, b"\x88\x02\x03\xE9");
        let silent = last_frame.elapsed();
        assert!(silent + Duration::from_millis(60) >= IDLE, "{silent:?}");
        assert!(silent < IDLE + Duration::from_millis(250), "{silent:?}");
        drop(client);
        server.await.expect("server task");
    }

    // The device-loss hook runs every 100 ms while the server idles, on its
    // own thread, and never again once `server_run` has returned.
    #[test]
    fn device_loss_is_polled_while_idle_and_not_after_run() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&calls);
        let server = server_start(GufoHttpServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            max_request_body_bytes: 1024,
            max_connections: 1,
            sse_heartbeat_interval: Duration::from_secs(15),
            keep_alive: true,
            keep_alive_idle_timeout: Duration::from_secs(5),
            max_requests_per_connection: 1,
            handler: Box::new(|_, _| {}),
            device_lost: Some(Box::new(move || {
                counted.fetch_add(1, Ordering::SeqCst);
                false
            })),
            liveness: None,
        })
        .expect("start");
        std::thread::scope(|scope| {
            let run = scope.spawn(|| server_run(&server));
            std::thread::sleep(Duration::from_millis(450));
            server_stop(&server);
            run.join().expect("run thread").expect("run");
        });
        let polled = calls.load(Ordering::SeqCst);
        assert!((2..=6).contains(&polled), "{polled}");
        std::thread::sleep(Duration::from_millis(250));
        assert_eq!(calls.load(Ordering::SeqCst), polled);
    }
}
