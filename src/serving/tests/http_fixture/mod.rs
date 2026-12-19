#![allow(dead_code)]

//! A running server over a fake text backend (`RunningServer` and
//! `FakeBackend` of `tests/cli/http_server_test.cpp`).

use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use gufo_core::sampling::SamplingConfig;
use gufo_core::text::{
    CancellationCheck, ChatRequest, DEVICE_LOST_MESSAGE, Error, GenerationErrorCode,
    ReasoningOptions, Result,
};
use gufo_serve::backend::InitialOutputState;
use gufo_serve::backend::{
    FinishReason, GenerationRequest, GenerationResult, PromptAdmissionBudget, PromptProgress,
    SamplingDefaults, SessionState, SharedState, StreamCallbacks, TextGenerationBackend,
    TokenCallback, TokenPiece, ToolFormat,
};
use gufo_serve::http::server::{HttpServer, HttpServices};
use gufo_serve::http::{HttpResponse, HttpServerOptions, StreamLog};
use gufo_serve::logprobs::{DecodedLogprob, DecodedLogprobs};

use crate::common::Semaphore;

#[derive(Clone, Default)]
pub struct Call {
    pub prompt: String,
    pub chat: ChatRequest,
    pub max_tokens: usize,
    pub sampling: SamplingConfig,
    pub client_id: String,
    pub stop_sequences: Vec<String>,
}

pub struct FakeBackend {
    /// The served names, the primary first.
    pub names: Mutex<Vec<String>>,
    /// What `render_chat_prompt` returns, or the template error it raises.
    pub rendered_prompt: Mutex<Option<String>>,
    pub render_error: Mutex<Option<String>>,
    /// The request `render_chat_prompt` saw last.
    pub rendered_chat: Mutex<ChatRequest>,
    pub calls: AtomicI32,
    pub failure: AtomicI32,
    pub wait_for_disconnect: AtomicBool,
    pub disconnected: AtomicBool,
    pub entered: Semaphore,
    pub finished: Semaphore,
    /// Reports a `StopSequence` finish on this sequence when nonempty.
    pub forced_stop_sequence: Mutex<String>,
    pub reasoning: Mutex<ReasoningOptions>,
    pub defaults: Mutex<SamplingDefaults>,
    pub last_ignore_eos: AtomicBool,
    /// `cache_prompt` of the last raw completion.
    pub last_cache_prompt: AtomicBool,
    pub last_cache_persist: AtomicBool,
    pub last_cache_capture: AtomicBool,
    pub sessions: Mutex<Vec<SessionState>>,
    pub shared: Mutex<Option<SharedState>>,
    pub prompt_budget: Mutex<Option<PromptAdmissionBudget>>,
    /// Prompt progress that started requests report before generating.
    pub progress: Mutex<Vec<PromptProgress>>,
    pub image_support: AtomicBool,
    /// What `/props` reports as `model_path` and `build_info`.
    pub served_path: Mutex<String>,
    pub served_build: Mutex<String>,
    pub lost: AtomicBool,
    /// Reports a panicked scheduler ([`GenerationErrorCode::SchedulerFailed`]).
    pub scheduler_failed: AtomicBool,
    /// Started requests report an admission first, as a scheduler does.
    pub admit: AtomicBool,
    pub token_delay: Mutex<Duration>,
    /// Streams the output as these pieces when nonempty.
    pub pieces: Mutex<Vec<Vec<u8>>>,
    /// The tool format chat requests report as admitted.
    pub tool_format: Mutex<Option<ToolFormat>>,
    /// What `count_chat_tokens` reports; `None` cannot count.
    pub chat_token_count: Mutex<Option<usize>>,
    /// The messages and tools of the last counted request.
    pub counted: Mutex<(usize, usize)>,
    /// The last counted request.
    pub counted_chat: Mutex<ChatRequest>,
    /// Makes `count_chat_tokens` fail: 1 with an invalid prompt, 2 with a
    /// prompt too large.
    pub count_failure: AtomicI32,
    /// What `tokenize` returns; `None` cannot tokenize. Token pieces are
    /// `<ID>`, except 255, which is the lone byte 0xFF.
    pub token_ids: Mutex<Option<Vec<u32>>>,
    /// The text `tokenize` saw last.
    pub tokenized_text: Mutex<String>,
    me: Weak<FakeBackend>,
    last: Mutex<Call>,
    output: Mutex<Vec<u8>>,
    initial: Mutex<InitialOutputState>,
}

impl FakeBackend {
    fn new(me: Weak<FakeBackend>) -> Self {
        Self {
            calls: AtomicI32::new(0),
            failure: AtomicI32::new(0),
            wait_for_disconnect: AtomicBool::new(false),
            disconnected: AtomicBool::new(false),
            entered: Semaphore::default(),
            finished: Semaphore::default(),
            forced_stop_sequence: Mutex::new(String::new()),
            reasoning: Mutex::new(ReasoningOptions::default()),
            defaults: Mutex::new(SamplingDefaults::default()),
            last_ignore_eos: AtomicBool::new(false),
            last_cache_prompt: AtomicBool::new(true),
            last_cache_persist: AtomicBool::new(true),
            last_cache_capture: AtomicBool::new(true),
            sessions: Mutex::new(Vec::new()),
            shared: Mutex::new(None),
            prompt_budget: Mutex::new(None),
            progress: Mutex::new(Vec::new()),
            image_support: AtomicBool::new(false),
            served_path: Mutex::new(String::new()),
            served_build: Mutex::new(String::new()),
            lost: AtomicBool::new(false),
            scheduler_failed: AtomicBool::new(false),
            admit: AtomicBool::new(false),
            token_delay: Mutex::new(Duration::ZERO),
            pieces: Mutex::new(Vec::new()),
            tool_format: Mutex::new(None),
            chat_token_count: Mutex::new(None),
            counted: Mutex::new((0, 0)),
            counted_chat: Mutex::new(ChatRequest::default()),
            count_failure: AtomicI32::new(0),
            token_ids: Mutex::new(None),
            tokenized_text: Mutex::new(String::new()),
            me,
            last: Mutex::new(Call::default()),
            output: Mutex::new(b"ok".to_vec()),
            initial: Mutex::new(InitialOutputState::Auto),
            names: Mutex::new(vec!["test".into()]),
            rendered_prompt: Mutex::new(None),
            render_error: Mutex::new(None),
            rendered_chat: Mutex::new(ChatRequest::default()),
        }
    }

    pub fn last_call(&self) -> Call {
        self.last.lock().expect("last").clone()
    }

    pub fn set_output(&self, text: Vec<u8>) {
        *self.output.lock().expect("output") = text;
    }

    /// Whether chat output starts inside a reasoning block, as after a
    /// template that opens `<think>`.
    pub fn set_initial_output_state(&self, state: InitialOutputState) {
        *self.initial.lock().expect("initial") = state;
    }
}

type Deferred = Box<
    dyn for<'a> FnOnce(&FakeBackend, Option<TokenCallback<'a>>) -> Result<GenerationResult> + Send,
>;

impl FakeBackend {
    /// A request reporting the configured admission and prompt progress
    /// before `run`, and `tool_format`; without any, the default deferred
    /// request.
    fn with_progress(
        &self,
        run: Deferred,
        tool_format: Option<ToolFormat>,
    ) -> Option<Box<dyn GenerationRequest>> {
        let progress = self.progress.lock().expect("progress").clone();
        let admit = self.admit.load(Ordering::SeqCst);
        if progress.is_empty() && !admit && tool_format.is_none() {
            return None;
        }
        Some(Box::new(ProgressRequest {
            backend: self.me.upgrade().expect("backend"),
            progress,
            admit,
            run: Some(run),
            tool_format,
        }))
    }
}

/// Reports an optional admission and fixed prompt progress, then generates.
struct ProgressRequest {
    backend: Arc<FakeBackend>,
    progress: Vec<PromptProgress>,
    admit: bool,
    run: Option<Deferred>,
    tool_format: Option<ToolFormat>,
}

impl GenerationRequest for ProgressRequest {
    fn wait(&mut self, on_token: Option<TokenCallback<'_>>) -> Result<GenerationResult> {
        self.wait_streaming(StreamCallbacks { on_token, ..StreamCallbacks::default() })
    }

    fn wait_streaming(&mut self, callbacks: StreamCallbacks<'_>) -> Result<GenerationResult> {
        let StreamCallbacks { on_token, mut on_progress, on_start } = callbacks;
        let mut cancelled = false;
        if self.admit
            && let Some(on_start) = on_start
        {
            cancelled = !on_start();
        }
        for progress in &self.progress {
            if let Some(callback) = on_progress.as_mut()
                && !callback(progress)
            {
                cancelled = true;
                break;
            }
        }
        let run = self.run.take().ok_or_else(|| Error::logic("request consumed"))?;
        let mut result = run(&self.backend, on_token)?;
        result.cancelled |= cancelled;
        Ok(result)
    }

    fn cancel(&self) {}

    fn tool_format(&self) -> Option<ToolFormat> {
        self.tool_format
    }
}

impl TextGenerationBackend for FakeBackend {
    fn model_id(&self) -> String {
        "test".into()
    }

    fn model_ids(&self) -> Vec<String> {
        self.names.lock().expect("names").clone()
    }

    fn ready(&self) -> bool {
        true
    }

    fn count_tokens(&self, text: &str) -> usize {
        text.len()
    }

    fn count_chat_tokens(&self, request: &ChatRequest) -> Result<Option<usize>> {
        *self.counted_chat.lock().expect("counted") = request.clone();
        *self.counted.lock().expect("counted") = (request.messages.len(), request.tools.len());
        match self.count_failure.load(Ordering::SeqCst) {
            1 => return Err(Error::invalid("invalid counting prompt")),
            2 => return Err(Error::length("counting prompt too large")),
            _ => {}
        }
        Ok(*self.chat_token_count.lock().expect("count"))
    }

    fn reasoning_defaults(&self) -> ReasoningOptions {
        *self.reasoning.lock().expect("reasoning")
    }

    fn render_chat_prompt(&self, request: &ChatRequest) -> Result<Option<String>> {
        *self.rendered_chat.lock().expect("rendered") = request.clone();
        if let Some(message) = self.render_error.lock().expect("error").clone() {
            return Err(Error::invalid(message));
        }
        Ok(self.rendered_prompt.lock().expect("prompt").clone())
    }

    fn tokenize(&self, text: &str) -> Result<Option<Vec<u32>>> {
        *self.tokenized_text.lock().expect("text") = text.to_owned();
        Ok(self.token_ids.lock().expect("ids").clone())
    }

    fn token_pieces(&self, tokens: &[u32]) -> Result<Option<Vec<Vec<u8>>>> {
        if self.token_ids.lock().expect("ids").is_none() {
            return Ok(None);
        }
        Ok(Some(
            tokens
                .iter()
                .map(
                    |&token| {
                        if token == 255 { vec![0xFF] } else { format!("<{token}>").into_bytes() }
                    },
                )
                .collect(),
        ))
    }

    fn max_context(&self) -> u32 {
        65536
    }

    fn session_states(&self) -> Vec<SessionState> {
        self.sessions.lock().expect("sessions").clone()
    }

    fn shared_state(&self) -> Option<SharedState> {
        *self.shared.lock().expect("shared")
    }

    fn prompt_admission_budget(&self) -> Option<PromptAdmissionBudget> {
        *self.prompt_budget.lock().expect("prompt budget")
    }

    fn supports_images(&self) -> bool {
        self.image_support.load(Ordering::SeqCst)
    }

    fn model_path(&self) -> String {
        self.served_path.lock().expect("path").clone()
    }

    fn build_info(&self) -> String {
        self.served_build.lock().expect("build").clone()
    }

    fn device_lost(&self) -> bool {
        self.lost.load(Ordering::SeqCst)
    }

    fn fatal_failure(&self) -> Option<GenerationErrorCode> {
        if self.scheduler_failed.load(Ordering::SeqCst) {
            Some(GenerationErrorCode::SchedulerFailed)
        } else {
            self.device_lost().then_some(GenerationErrorCode::DeviceLost)
        }
    }

    fn sampling_defaults(&self) -> SamplingDefaults {
        self.defaults.lock().expect("defaults").clone()
    }

    /// Records `ignore_eos` and runs the default deferred completion, after
    /// any configured prompt progress.
    fn start_complete(
        &self,
        prompt: &str,
        max_tokens: usize,
        sampling: &SamplingConfig,
        _: Option<CancellationCheck>,
        _: bool,
        ignore_eos: bool,
        client_id: &str,
        stop_sequences: &[String],
        _: bool,
        cache_prompt: bool,
        cache_persist: bool,
        cache_capture: bool,
        lora: &[gufo_core::text::lora::TextLoraScale],
    ) -> Result<Option<Box<dyn GenerationRequest>>> {
        gufo_serve::backend::refuse_lora(lora)?;
        self.last_ignore_eos.store(ignore_eos, Ordering::SeqCst);
        let (prompt, sampling) = (prompt.to_owned(), sampling.clone());
        let (client_id, stop_sequences) = (client_id.to_owned(), stop_sequences.to_vec());
        Ok(self.with_progress(
            Box::new(move |backend, on_token| {
                backend.complete(
                    &prompt,
                    max_tokens,
                    &sampling,
                    None,
                    on_token,
                    &client_id,
                    &stop_sequences,
                    cache_prompt,
                    cache_persist,
                    cache_capture,
                )
            }),
            None,
        ))
    }

    fn start_chat(
        &self,
        request: &ChatRequest,
        max_tokens: usize,
        sampling: &SamplingConfig,
        _: Option<CancellationCheck>,
        _: bool,
    ) -> Result<Option<Box<dyn GenerationRequest>>> {
        let (request, sampling) = (request.clone(), sampling.clone());
        let tool_format = *self.tool_format.lock().expect("tool format");
        Ok(self.with_progress(
            Box::new(move |backend, on_token| {
                backend.chat(&request, max_tokens, &sampling, None, on_token)
            }),
            tool_format,
        ))
    }

    fn initial_output_state(&self, _: &ChatRequest) -> InitialOutputState {
        *self.initial.lock().expect("initial")
    }

    fn complete(
        &self,
        prompt: &str,
        max_tokens: usize,
        sampling: &SamplingConfig,
        is_cancelled: Option<&CancellationCheck>,
        on_token: Option<&mut dyn FnMut(&TokenPiece<'_>) -> bool>,
        client_id: &str,
        stop_sequences: &[String],
        cache_prompt: bool,
        cache_persist: bool,
        cache_capture: bool,
    ) -> Result<GenerationResult> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.last_cache_prompt.store(cache_prompt, Ordering::SeqCst);
        self.last_cache_persist.store(cache_persist, Ordering::SeqCst);
        self.last_cache_capture.store(cache_capture, Ordering::SeqCst);
        match self.failure.load(Ordering::SeqCst) {
            1 => return Err(Error::length("context exceeded")),
            2 => return Err(Error::invalid("invalid prompt")),
            9 => {
                return Err(Error::prompt_too_long(300_000, 262_143, "prompt exceeds the context"));
            }
            // A failed probe: the backend reports device loss from then on.
            3 => {
                self.lost.store(true, Ordering::SeqCst);
                return Err(Error::generation(
                    GenerationErrorCode::DeviceLost,
                    DEVICE_LOST_MESSAGE,
                ));
            }
            // A failure on a device that still accepts work.
            4 => return Err(Error::runtime("unspecified launch failure")),
            5 => return Err(Error::runtime("")),
            _ => {}
        }
        let mut result = GenerationResult::default();
        if self.wait_for_disconnect.load(Ordering::SeqCst) {
            self.entered.release();
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                let disconnected = is_cancelled.is_some_and(|c| c());
                self.disconnected.store(disconnected, Ordering::SeqCst);
                if disconnected || Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            self.finished.release();
            result.cancelled = self.disconnected.load(Ordering::SeqCst);
            return Ok(result);
        }
        {
            let mut last = self.last.lock().expect("last");
            *last = Call {
                prompt: prompt.to_owned(),
                chat: ChatRequest::default(),
                max_tokens,
                sampling: sampling.clone(),
                client_id: client_id.to_owned(),
                stop_sequences: stop_sequences.to_vec(),
            };
            result.text = self.output.lock().expect("output").clone();
        }
        result.prompt_tokens = 10;
        result.cached_prompt_tokens = 8;
        result.cache_hit = true;
        result.draft_accepted_tokens = 4;
        result.draft_rounds = 2;
        result.draft_tokens = 8;
        result.prefill_tokens = 2;
        result.prefill_ms = 4.0;
        result.completion_tokens = 1;
        result.decode_ms = 2.0;
        result.finish_reason =
            if max_tokens == 1 { FinishReason::Length } else { FinishReason::Stop };
        let forced = self.forced_stop_sequence.lock().expect("stop").clone();
        if !forced.is_empty() {
            result.finish_reason = FinishReason::StopSequence;
            result.stop_sequence = forced;
        }
        // 8 ends successfully without a token; 6 and 7 fail after one.
        let failure = self.failure.load(Ordering::SeqCst);
        let pieces = self.pieces.lock().expect("pieces").clone();
        if !pieces.is_empty() {
            result.text = pieces.concat();
        }
        if let Some(count) = sampling.logprobs {
            let mut probabilities = DecodedLogprobs::default();
            probabilities.entries.push(DecodedLogprob {
                id: 3,
                token: String::from_utf8_lossy(&result.text).into_owned(),
                logprob: -3.0,
            });
            if count > 0 {
                probabilities.entries.push(DecodedLogprob {
                    id: 1,
                    token: "alternative".into(),
                    logprob: -0.5,
                });
            }
            result.logprobs.push(probabilities);
        }
        if let Some(on_token) = on_token
            && failure != 8
        {
            std::thread::sleep(*self.token_delay.lock().expect("delay"));
            if pieces.is_empty() {
                let _ = on_token(&TokenPiece::with_logprobs(&result.text, result.logprobs.first()));
            }
            for piece in &pieces {
                if !on_token(&TokenPiece::new(piece)) {
                    break;
                }
            }
        }
        match failure {
            6 => Err(Error::runtime("context exceeded")),
            7 => {
                self.lost.store(true, Ordering::SeqCst);
                Err(Error::generation(GenerationErrorCode::DeviceLost, DEVICE_LOST_MESSAGE))
            }
            _ => Ok(result),
        }
    }

    fn chat(
        &self,
        request: &ChatRequest,
        max_tokens: usize,
        sampling: &SamplingConfig,
        is_cancelled: Option<&CancellationCheck>,
        on_token: Option<&mut dyn FnMut(&TokenPiece<'_>) -> bool>,
    ) -> Result<GenerationResult> {
        let result = self.complete(
            "",
            max_tokens,
            sampling,
            is_cancelled,
            on_token,
            &request.client_id,
            &request.stop_sequences,
            request.cache_prompt,
            request.cache_persist,
            request.cache_capture,
        )?;
        self.last.lock().expect("last").chat = request.clone();
        Ok(result)
    }
}

pub struct RunningServer {
    pub backend: Arc<FakeBackend>,
    pub server: Arc<HttpServer>,
    /// Released when the accept loop returns.
    pub run_finished: Arc<Semaphore>,
    /// Holds `/sse-held` open after its first event until released.
    pub held_stream: Arc<Semaphore>,
    worker: Option<JoinHandle<()>>,
}

impl RunningServer {
    pub fn new(options: HttpServerOptions) -> Self {
        Self::start("127.0.0.1", options, false)
    }

    /// A server listening on `host` (an IPv6 address, say).
    pub fn on_host(host: &str) -> Self {
        Self::start(host, HttpServerOptions::default(), false)
    }

    /// A server whose accept loop handles SIGINT and SIGTERM, as the CLI's.
    pub fn with_signals(options: HttpServerOptions) -> Self {
        Self::start("127.0.0.1", options, true)
    }

    fn start(host: &str, options: HttpServerOptions, handle_signals: bool) -> Self {
        let backend = Arc::new_cyclic(|me| FakeBackend::new(me.clone()));
        let dynamic: Arc<dyn TextGenerationBackend> = backend.clone();
        let server = Arc::new(
            HttpServer::new(host, 0, Some(dynamic), HttpServices::default(), options)
                .expect("server"),
        );
        server.add(
            "POST",
            "/echo",
            Arc::new(|request, _| Ok(HttpResponse::new(200, "OK", request.body.clone()))),
        );
        server.add(
            "POST",
            "/stream-error",
            Arc::new(|_, _| {
                Ok(HttpResponse {
                    streaming_body: Some(Box::new(|write| {
                        let _ = write(b"first chunk");
                        Err(Error::runtime("injected stream failure"))
                    })),
                    ..HttpResponse::default()
                })
            }),
        );
        server.add(
            "POST",
            "/stream",
            Arc::new(|request, _| {
                let log = Arc::new(Mutex::new(StreamLog::default()));
                let fail = !request.body.is_empty();
                let reported = request.body == b"reported";
                let body_log = log.clone();
                Ok(HttpResponse {
                    streaming_body: Some(Box::new(move |write| {
                        let _ = write(b"a\0b");
                        let _ = write(b"");
                        let _ = write(b"end");
                        let mut log = body_log.lock().expect("log");
                        if fail {
                            log.error_code = "injected".into();
                        }
                        log.error_event_sent = reported;
                        Ok(())
                    })),
                    stream_log: Some(log),
                    ..HttpResponse::default()
                })
            }),
        );
        let event_stream = || vec![("Content-Type".to_owned(), "text/event-stream".to_owned())];
        server.add(
            "POST",
            "/sse-idle",
            Arc::new(move |_, _| {
                Ok(HttpResponse {
                    headers: event_stream(),
                    streaming_body: Some(Box::new(|write| {
                        let _ = write(b"data: first\n\n");
                        std::thread::sleep(Duration::from_millis(90));
                        let _ = write(b"data: last\n\n");
                        let _ = write(b"data: [DONE]\n\n");
                        Ok(())
                    })),
                    ..HttpResponse::default()
                })
            }),
        );
        // Streams one event, then holds the response open until the test
        // releases `held_stream`.
        let held_stream = Arc::new(Semaphore::default());
        let held = held_stream.clone();
        server.add(
            "POST",
            "/sse-held",
            Arc::new(move |_, _| {
                let held = held.clone();
                Ok(HttpResponse {
                    headers: event_stream(),
                    streaming_body: Some(Box::new(move |write| {
                        let _ = write(b"data: first\n\n");
                        held.acquire();
                        let _ = write(b"data: [DONE]\n\n");
                        Ok(())
                    })),
                    ..HttpResponse::default()
                })
            }),
        );
        server.add(
            "POST",
            "/sse-finish",
            Arc::new(move |request, _| {
                let fail = !request.body.is_empty();
                Ok(HttpResponse {
                    headers: event_stream(),
                    streaming_body: Some(Box::new(move |write| {
                        let _ = write(b"data: first\n\n");
                        if fail {
                            return Err(Error::runtime("injected SSE failure"));
                        }
                        let _ = write(b"data: [DONE]\n\n");
                        Ok(())
                    })),
                    ..HttpResponse::default()
                })
            }),
        );
        server.start().expect("start");
        let running = server.clone();
        let run_finished = Arc::new(Semaphore::default());
        let finished = run_finished.clone();
        let worker = std::thread::spawn(move || {
            running.run(handle_signals);
            finished.release();
        });
        Self { backend, server, run_finished, held_stream, worker: Some(worker) }
    }

    pub fn connect(&self) -> TcpStream {
        let stream = TcpStream::connect(("127.0.0.1", self.server.port())).expect("connect");
        stream.set_read_timeout(Some(Duration::from_secs(3))).expect("timeout");
        stream
    }

    /// Sends raw bytes and reads the whole response; a half-close lets
    /// truncated-body requests finish without timing-dependent sleeps.
    pub fn send(&self, request: &str, half_close: bool) -> String {
        let mut stream = self.connect();
        stream.write_all(request.as_bytes()).expect("send");
        if half_close {
            let _ = stream.shutdown(Shutdown::Write);
        }
        let mut response = Vec::new();
        let _ = stream.read_to_end(&mut response);
        String::from_utf8_lossy(&response).into_owned()
    }

    pub fn post(&self, path: &str, body: &str) -> String {
        self.send(
            &format!("POST {path} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()),
            false,
        )
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        self.server.stop();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

pub fn expect_status(response: &str, status: u16) {
    assert!(response.starts_with(&format!("HTTP/1.1 {status} ")), "expected {status}:\n{response}");
}

/// The `X-Request-ID` a response carries, whatever case the transport
/// writes its name in (`ResponseRequestId`); empty when absent.
pub fn response_request_id(response: &str) -> &str {
    const NAME: &str = "\r\nx-request-id: ";
    let head = response.find("\r\n\r\n").map_or(response, |end| &response[..end + 2]);
    head.to_ascii_lowercase().find(NAME).map_or("", |at| {
        let begin = at + NAME.len();
        let end = head[begin..].find("\r\n").map_or(head.len(), |end| begin + end);
        &response[begin..end]
    })
}

pub fn body_of(response: &str) -> &str {
    response.find("\r\n\r\n").map_or("", |position| &response[position + 4..])
}
