//! Text adapters on the serving backend and its routes (Gufo #1536, #1978;
//! `TestAdapterCapacityFinalization`, `TestDeferredChatKeepsItsSelection`
//! and `TestLoraHttp` of
//! `tests/serving/text/text_generation_scheduler_test.cpp`), on the fake
//! runner with its adapter capability: "a" adds 20 and "b" 40 to the
//! sampled token at scale one.

mod fake_cache;
mod scheduler_fixture;

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use gufo_core::json::{self, Value};
use gufo_core::sampling::SamplingConfig;
use gufo_core::text::lora::{TextAdapterKind, TextLoraFile, TextLoraOptions, TextLoraScale};
use gufo_core::text::{ChatMessage, ChatRequest, ChatRole};
use gufo_serve::backend::{self, TextGenerationBackend};
use gufo_serve::http::HttpServerOptions;
use gufo_serve::http::server::{HttpServer, HttpServices};
use gufo_serve::pool::TextRunnerPool;
use gufo_serve::scheduled_backend::ScheduledBackend;
use gufo_serve::scheduler::TextSchedulerPolicy;
use gufo_serve::text_lora::TextLoraRegistry;

use scheduler_fixture::*;

fn options(files: &[(&str, f32)], init_without_apply: bool) -> TextLoraOptions {
    TextLoraOptions {
        files: files
            .iter()
            .map(|&(path, scale)| TextLoraFile {
                path: path.into(),
                scale,
                kind: TextAdapterKind::Lora,
            })
            .collect(),
        init_without_apply,
    }
}

fn control() -> Arc<FakeControl> {
    FakeControl::new(Config { text_lora: true, ..Config::default() })
}

/// The runner fits its sessions once, with the pool's size, after every
/// default validated; a failing default fits nothing.
#[test]
fn registration_fits_the_sessions_once_after_the_defaults() {
    let control = control();
    let runner = FakeRunner::new(control.clone());
    let overflowing = options(&[("a", 1.0), ("b", f32::MAX)], false);
    let error = TextLoraRegistry::for_sessions(&runner, &overflowing, 3).err().expect("refused");
    assert!(error.message().contains("multiplier"), "{}", error.message());
    assert!(control.lora_finalized.lock().expect("finalized").is_empty());
    let registry =
        TextLoraRegistry::for_sessions(&runner, &options(&[("a", 1.0), ("b", 1.0)], false), 3)
            .expect("registry");
    assert_eq!(registry.map(|registry| registry.len()), Some(2));
    assert_eq!(*control.lora_finalized.lock().expect("finalized"), [3]);
    // No files: no registry and nothing to fit.
    assert!(TextLoraRegistry::for_sessions(&runner, &options(&[], true), 3).unwrap().is_none());
    assert_eq!(control.lora_finalized.lock().expect("finalized").len(), 1);
}

/// A chat whose prompt preparation fails at its start prepares again when
/// waited, with the selection admitted at its start, also after the
/// defaults changed and the backend is gone.
#[test]
fn a_deferred_chat_keeps_its_selection() {
    for inherit in [true, false] {
        let control = control();
        let runner = FakeRunner::new(control.clone());
        let registry = TextLoraRegistry::for_sessions(&runner, &options(&[("a", 1.0)], false), 1)
            .expect("registry")
            .expect("files");
        let pool = Arc::new(TextRunnerPool::new(Arc::new(runner), 1, None).expect("pool"));
        let backend: Arc<dyn TextGenerationBackend> = Arc::new(
            ScheduledBackend::new(pool, TextSchedulerPolicy::default())
                .expect("backend")
                .with_text_lora(registry),
        );
        let mut chat = ChatRequest::new(vec![ChatMessage::new(ChatRole::User, "x")]);
        if !inherit {
            chat.lora = vec![TextLoraScale { id: 0, scale: 1.0 }];
        }
        let greedy = SamplingConfig::with_temperature(0.0);
        let admitted = backend.chat(&chat, 1, &greedy, None, None).expect("chat").tokens;
        assert_eq!(admitted.len(), 1, "inherit {inherit}");
        control.render_failures.store(1, Ordering::Relaxed);
        let mut generation =
            backend::start_chat(&backend, &chat, 1, &greedy, None, false).expect("start");
        backend.replace_lora(&[TextLoraScale { id: 0, scale: 0.5 }]).expect("replace");
        if inherit {
            let changed = backend.chat(&chat, 1, &greedy, None, None).expect("chat").tokens;
            assert_ne!(changed, admitted, "a new chat takes the new defaults");
        }
        // The request owns what it needs once the backend is released.
        drop(backend);
        assert_eq!(
            generation.wait(None).expect("wait").tokens,
            admitted,
            "a deferred chat keeps the selection admitted at its start (inherit {inherit})"
        );
    }
}

struct Server {
    server: Arc<HttpServer>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Server {
    fn new(backend: Arc<dyn TextGenerationBackend>) -> Self {
        let server = Arc::new(
            HttpServer::new(
                "127.0.0.1",
                0,
                Some(backend),
                HttpServices::default(),
                HttpServerOptions::default(),
            )
            .expect("server"),
        );
        server.start().expect("start");
        let running = server.clone();
        let worker = std::thread::spawn(move || running.run(false));
        Self { server, worker: Some(worker) }
    }

    fn send(&self, request: &str) -> String {
        let mut stream = TcpStream::connect(("127.0.0.1", self.server.port())).expect("connect");
        stream.set_read_timeout(Some(Duration::from_secs(10))).expect("timeout");
        stream.write_all(request.as_bytes()).expect("send");
        let mut response = Vec::new();
        let _ = stream.read_to_end(&mut response);
        String::from_utf8_lossy(&response).into_owned()
    }

    fn post(&self, path: &str, body: &str) -> String {
        self.send(&format!(
            "POST {path} HTTP/1.1\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.server.stop();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn status(response: &str) -> u16 {
    response.split(' ').nth(1).and_then(|code| code.parse().ok()).unwrap_or(0)
}

fn body(response: &str) -> Value {
    let at = response.find("\r\n\r\n").expect("head") + 4;
    json::parse_str(&response[at..]).expect("json")
}

/// The token `/v1/completions` generated, which the fake decodes as its
/// number.
fn generated(response: &str) -> i64 {
    assert_eq!(status(response), 200, "{response}");
    let body = body(response);
    let choice = body.find("choices").expect("choices").items()[0].clone();
    choice.member_str("text", "").parse().expect("token")
}

/// `GET` and `POST /lora-adapters`, defaults and per-request selections of
/// the completion routes, and the rejections of every entry the decoder or
/// the registry refuses.
#[test]
fn adapters_over_http() {
    let control = control();
    let runner = FakeRunner::new(control.clone());
    let registry =
        TextLoraRegistry::for_sessions(&runner, &options(&[("a", 1.0), ("b", 2.0)], true), 1)
            .expect("registry")
            .expect("files");
    let pool = Arc::new(TextRunnerPool::new(Arc::new(runner), 1, None).expect("pool"));
    let backend = ScheduledBackend::new(pool, TextSchedulerPolicy::default())
        .expect("backend")
        .with_text_lora(registry);
    let http = Server::new(Arc::new(backend));

    let listed = http.send("GET /lora-adapters HTTP/1.1\r\nConnection: close\r\n\r\n");
    assert_eq!(status(&listed), 200, "{listed}");
    let listed = body(&listed);
    let entries = listed.items();
    assert_eq!(entries.len(), 2);
    for (id, entry) in entries.iter().enumerate() {
        assert_eq!(entry.member_size("id", usize::MAX), id);
        assert_eq!(entry.member_double("scale", -1.0), 0.0, "zero defaults");
        assert!(entry.find("steering").is_none(), "a LoRA lists no steering mode");
    }

    let raw = |extra: &str| {
        generated(
            &http.post("/v1/completions", &format!(r#"{{"prompt":"x","max_tokens":1{extra}}}"#)),
        )
    };
    let stock = raw("");
    assert_eq!(status(&http.post("/lora-adapters", r#"[{"id":0,"scale":1}]"#)), 200);
    for extra in ["", r#","lora":null"#, r#","lora":[]"#] {
        assert_eq!(raw(extra), stock + 20, "the defaults apply: {extra}");
    }
    assert_eq!(raw(r#","lora":[{"id":1,"scale":-0.5}]"#), stock - 20, "a request's own scales");
    assert_eq!(raw(r#","lora":[{"id":0,"scale":-0}]"#), stock, "a zero scale selects stock");
    // Scale times alpha overflows float32, but every final multiplier fits.
    assert_eq!(status(&http.post("/lora-adapters", r#"[{"id":0,"scale":1e38}]"#)), 200);
    assert_eq!(status(&http.post("/lora-adapters", r#"[{"id":0,"scale":1}]"#)), 200);
    for bad in [
        "{}",
        "null",
        "[{}]",
        r#"[{"id":2,"scale":1}]"#,
        r#"[{"id":0,"scale":1},{"id":0,"scale":0}]"#,
        r#"[{"id":-1,"scale":1}]"#,
        r#"[{"id":0.0,"scale":1}]"#,
        r#"[{"id":0,"scale":"1"}]"#,
        r#"[{"id":0,"scale":1e-99}]"#,
        r#"[{"id":0,"scale":1e-45}]"#,
        r#"[{"id":0,"scale":1e39}]"#,
        r#"[{"id":0,"scale":2e38}]"#,
        r#"[{"id":0,"scale":1},{"id":2,"scale":1}]"#,
    ] {
        assert_eq!(status(&http.post("/lora-adapters", bad)), 400, "{bad}");
    }
    assert_eq!(raw(""), stock + 20, "refused replacements keep the defaults");
    let llama =
        http.post("/completion", r#"{"prompt":"x","n_predict":1,"lora":[{"id":1,"scale":1}]}"#);
    assert_eq!(status(&llama), 200, "{llama}");
    assert_eq!(body(&llama).member_str("content", "").parse::<i64>().ok(), Some(stock + 40));
    let messages = r#""messages":[{"role":"user","content":"x"}],"max_tokens":1"#;
    for path in ["/v1/completions", "/v1/chat/completions", "/apply-template"] {
        let fields = if path == "/v1/completions" { r#""prompt":"x""# } else { messages };
        let refused = http.post(path, &format!(r#"{{{fields},"lora":[{{"id":2,"scale":1}}]}}"#));
        assert_eq!(status(&refused), 400, "{path}: {refused}");
    }
    assert_eq!(status(&http.post("/lora-adapters", "[]")), 200);
    assert_eq!(raw(""), stock, "an empty replacement zeroes every default");
}
