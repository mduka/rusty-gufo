#![allow(dead_code)]

//! A server with one service and `/metrics` scrapes of it
//! (`tests/serving/metrics/metrics_scrape.hpp`).

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use gufo_serve::http::HttpServerOptions;
use gufo_serve::http::server::{HttpServer, HttpServices};

/// A running server without a text backend.
pub struct ServiceServer {
    pub server: Arc<HttpServer>,
    worker: Option<JoinHandle<()>>,
}

impl ServiceServer {
    pub fn new(services: HttpServices) -> Self {
        let server = Arc::new(
            HttpServer::new("127.0.0.1", 0, None, services, HttpServerOptions::default())
                .expect("server"),
        );
        server.start().expect("start");
        let running = server.clone();
        let worker = std::thread::spawn(move || running.run(false));
        Self { server, worker: Some(worker) }
    }

    pub fn get(&self, path: &str) -> String {
        let mut stream = TcpStream::connect(("127.0.0.1", self.server.port())).expect("connect");
        stream.set_read_timeout(Some(Duration::from_secs(3))).expect("timeout");
        stream.write_all(format!("GET {path} HTTP/1.1\r\n\r\n").as_bytes()).expect("send");
        let mut response = Vec::new();
        let _ = stream.read_to_end(&mut response);
        String::from_utf8_lossy(&response).into_owned()
    }

    /// The body of a successful scrape of `path`.
    pub fn scrape(&self, path: &str) -> String {
        let response = self.get(path);
        assert!(response.starts_with("HTTP/1.1 200 "), "{response}");
        let split = response.find("\r\n\r\n").expect("head");
        assert!(response[..split].contains("Content-Type: text/plain; version=0.0.4\r\n"));
        response[split + 4..].to_owned()
    }
}

impl Drop for ServiceServer {
    fn drop(&mut self) {
        self.server.stop();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// The value of `series` in a scrape `body`.
pub fn sample(body: &str, series: &str) -> String {
    let text = format!("\n{body}");
    let prefix = format!("\n{series} ");
    let start = text.find(&prefix).unwrap_or_else(|| panic!("no sample {series} in\n{body}"))
        + prefix.len();
    let end = text[start..].find('\n').map_or(text.len(), |end| start + end);
    text[start..end].to_owned()
}

#[track_caller]
pub fn expect(body: &str, series: &str, value: &str) {
    assert_eq!(sample(body, series), value, "{series}");
}
