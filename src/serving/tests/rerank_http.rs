//! The rerank routes through the HTTP server (`TestRerankService` of
//! `tests/serving/api/http_server_test.cpp`): a server with only a rerank
//! service answers every rerank route, lists the model, reports readiness and
//! renders the rerank metrics; a text backend beside it does not shadow it;
//! without it the text server keeps its 501 stubs; a lost device shuts it
//! down.

#![allow(clippy::unwrap_used)]

mod common;
mod fake_rerank;
mod http_fixture;

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use gufo_ext_rerank::RerankStatus;
use gufo_serve::backend::TextGenerationBackend;
use gufo_serve::http::HttpServerOptions;
use gufo_serve::http::server::{HttpServer, HttpServices};
use gufo_serve::rerank_service::{RerankService, RerankServiceOptions};
use http_fixture::{RunningServer, expect_status};

const REQUEST: &str = r#"{"model":"rerank-test","query":"q","documents":["a","abc"]}"#;
const RANKED: &str =
    r#""results":[{"index":1,"relevance_score":3},{"index":0,"relevance_score":1}]"#;
const PATHS: [&str; 5] = ["/v1/rerank", "/v1/reranking", "/rerank", "/reranking", "/v2/rerank"];

fn options() -> RerankServiceOptions {
    RerankServiceOptions {
        model_root: "/nonexistent/reranker".into(),
        model_id: "rerank-test".into(),
        model_aliases: vec!["rerank-alias".into()],
    }
}

/// A service over a model that scores by size; `ready` false opens a
/// directory no provider claims, so the service fails to start
/// (`MakeRerankService`).
fn make_service(ready: bool) -> Arc<RerankService> {
    Arc::new(if ready {
        RerankService::new(fake_rerank::by_size(), options())
    } else {
        RerankService::open(&[], options())
    })
}

/// A running server without a text backend.
struct RerankServer {
    server: Arc<HttpServer>,
    worker: Option<JoinHandle<()>>,
}

impl RerankServer {
    fn new(
        backend: Option<Arc<dyn TextGenerationBackend>>,
        service: Option<Arc<RerankService>>,
        hook_calls: Option<Arc<AtomicUsize>>,
    ) -> Self {
        let server = Arc::new(
            HttpServer::new(
                "127.0.0.1",
                0,
                backend,
                HttpServices { rerank: service, ..HttpServices::default() },
                HttpServerOptions::default(),
            )
            .unwrap(),
        );
        if let Some(calls) = hook_calls {
            server.on_fatal_failure(move |_| {
                calls.fetch_add(1, Ordering::SeqCst);
            });
        }
        server.start().unwrap();
        let running = server.clone();
        let worker = std::thread::spawn(move || running.run(false));
        Self { server, worker: Some(worker) }
    }

    fn send(&self, request: &str) -> String {
        let mut stream = TcpStream::connect(("127.0.0.1", self.server.port())).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut response = Vec::new();
        let _ = stream.read_to_end(&mut response);
        String::from_utf8_lossy(&response).into_owned()
    }

    fn post(&self, path: &str, body: &str) -> String {
        self.send(&format!("POST {path} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()))
    }
}

impl Drop for RerankServer {
    fn drop(&mut self) {
        self.server.stop();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[test]
fn a_rerank_only_server_serves_lists_and_reports_ready() {
    let service = make_service(true);
    assert!(service.ready());
    let server = RerankServer::new(None, Some(service), None);
    for path in PATHS {
        let response = server.post(path, REQUEST);
        expect_status(&response, 200);
        assert!(response.contains(RANKED), "{path}: {response}");
        assert!(response.contains(r#""model":"rerank-test""#), "{response}");
        assert!(response.contains(r#""prompt_tokens":8"#), "{response}");
    }
    let tei = server.post("/rerank", r#"{"query":"q","texts":["a","abc"],"return_text":true}"#);
    expect_status(&tei, 200);
    assert!(
        tei.contains("\r\n\r\n[{\"index\":1,\"score\":3,\"text\":\"abc\"},{\"index\":0,\"score\":1,\"text\":\"a\"}]"),
        "{tei}"
    );
    // An empty name selects the loaded model, as in llama-server.
    let empty_model = server.post("/v1/rerank", r#"{"model":"","query":"q","documents":["a"]}"#);
    expect_status(&empty_model, 200);
    assert!(empty_model.contains(r#""model":"rerank-test""#), "{empty_model}");
    let missing_model =
        server.post("/v1/rerank", r#"{"model":"other","query":"q","documents":["a"]}"#);
    expect_status(&missing_model, 404);
    assert!(missing_model.contains(r#""code":"model_not_found""#), "{missing_model}");
    expect_status(
        &server.post("/v1/rerank", r#"{"model":"rerank-alias","query":"q","documents":["a"]}"#),
        200,
    );
    expect_status(&server.post("/v1/rerank", r#"{"query":"q"}"#), 400);
    expect_status(&server.send("GET /v1/rerank HTTP/1.1\r\n\r\n"), 405);
    let models = server.send("GET /v1/models HTTP/1.1\r\n\r\n");
    expect_status(&models, 200);
    assert!(models.contains(r#""id":"rerank-test""#), "{models}");
    assert!(models.contains(r#""id":"rerank-alias""#), "{models}");
    assert!(models.contains(r#""capability":"rerank""#), "{models}");
    let ready = server.send("GET /ready HTTP/1.1\r\n\r\n");
    expect_status(&ready, 200);
    assert!(ready.contains(r#""model":"rerank-test""#), "{ready}");
    let metrics = server.send("GET /metrics HTTP/1.1\r\n\r\n");
    expect_status(&metrics, 200);
    assert!(metrics.contains("gufo_rerank_requests_total{status=\"ok\"}"), "{metrics}");
    // Routes of other modalities stay absent.
    expect_status(
        &server.send("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}"),
        404,
    );
}

#[test]
fn with_a_text_backend_too_the_service_answers_instead_of_the_stubs() {
    let text = RunningServer::new(HttpServerOptions::default());
    let backend: Arc<dyn TextGenerationBackend> = text.backend.clone();
    let server = RerankServer::new(Some(backend), Some(make_service(true)), None);
    for path in PATHS {
        let response = server.post(path, REQUEST);
        expect_status(&response, 200);
        assert!(response.contains(RANKED), "{path}: {response}");
    }
}

#[test]
fn a_service_that_failed_to_start_answers_503() {
    let service = make_service(false);
    assert!(!service.ready());
    let server = RerankServer::new(None, Some(service), None);
    let response = server.post("/v1/rerank", REQUEST);
    expect_status(&response, 503);
    assert!(response.contains(r#""code":"rerank_service_unavailable""#), "{response}");
    expect_status(&server.send("GET /ready HTTP/1.1\r\n\r\n"), 503);
    let models = server.send("GET /v1/models HTTP/1.1\r\n\r\n");
    assert!(!models.contains("rerank-test"), "{models}");
}

#[test]
fn without_a_rerank_service_the_routes_are_absent_or_the_text_stubs() {
    // A server with no text backend does not serve the routes.
    let server = RerankServer::new(None, None, None);
    for path in PATHS {
        expect_status(&server.post(path, REQUEST), 404);
    }
    // One with a backend keeps its llama-server stubs.
    let text = RunningServer::new(HttpServerOptions::default());
    for path in PATHS {
        let response = text.post(path, REQUEST);
        expect_status(&response, 501);
        assert!(response.contains(r#""code":"not_implemented""#), "{path}: {response}");
    }
}

#[test]
fn a_lost_device_answers_503_runs_the_hook_once_and_fails_health() {
    let service = Arc::new(RerankService::new(
        fake_rerank::model(|_, _, _, _, _, _| RerankStatus::DeviceLost),
        RerankServiceOptions { model_aliases: Vec::new(), ..options() },
    ));
    let hook_calls = Arc::new(AtomicUsize::new(0));
    let server = RerankServer::new(None, Some(service), Some(hook_calls.clone()));
    expect_status(&server.send("GET /health HTTP/1.1\r\n\r\n"), 200);
    let lost = server.post("/v1/rerank", REQUEST);
    expect_status(&lost, 503);
    assert!(lost.contains(r#""code":"device_lost""#), "{lost}");
    assert_eq!(hook_calls.load(Ordering::SeqCst), 1);
    expect_status(&server.send("GET /health HTTP/1.1\r\n\r\n"), 503);
    expect_status(&server.post("/rerank", REQUEST), 503);
    assert_eq!(hook_calls.load(Ordering::SeqCst), 1);
}
