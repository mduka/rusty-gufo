//! The rerank routes and service against injected models
//! (`tests/serving/api/rerank_api_test.cpp`): no model files, no device and
//! no socket. The tests call the HTTP handler directly.

#![allow(clippy::unwrap_used)]

mod fake_rerank;

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use gufo_core::json::{self, Value};
use gufo_ext_rerank::{
    EmbeddingPart, EmbeddingPartType, RerankInput, RerankModel, RerankRequestOptions, RerankScores,
    RerankStatus,
};
use gufo_serve::http::{HttpRequest, HttpResponse};
use gufo_serve::rerank_api::{handle_rerank_api_request, is_rerank_api_path};
use gufo_serve::rerank_service::{
    MAX_DOCUMENTS, RerankProvider, RerankService, RerankServiceOptions,
};

type Cancel = Option<Arc<dyn Fn() -> bool + Send + Sync>>;

fn text_input(text: &str) -> RerankInput {
    RerankInput::text(text)
}

fn text_inputs(texts: &[&str]) -> Vec<RerankInput> {
    texts.iter().map(|text| text_input(text)).collect()
}

/// A change to a model's scores after it computed them.
type Corrupt = fn(&mut RerankScores);

/// What the fixture's model saw and how it answers.
struct Recorder {
    calls: usize,
    // The text of the query and documents, and the parts as passed.
    query: String,
    documents: Vec<String>,
    query_input: RerankInput,
    inputs: Vec<RerankInput>,
    options: RerankRequestOptions,
    status: RerankStatus,
    failed_index: usize,
    corrupt: Option<Corrupt>,
    during: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl Default for Recorder {
    fn default() -> Self {
        Self {
            calls: 0,
            query: String::new(),
            documents: Vec::new(),
            query_input: RerankInput::default(),
            inputs: Vec::new(),
            options: RerankRequestOptions::default(),
            status: RerankStatus::Ok,
            failed_index: 1,
            corrupt: None,
            during: None,
        }
    }
}

fn options(model_id: &str, aliases: &[&str]) -> RerankServiceOptions {
    RerankServiceOptions {
        model_id: model_id.into(),
        model_aliases: aliases.iter().map(|alias| (*alias).to_owned()).collect(),
        ..RerankServiceOptions::default()
    }
}

/// A service over a model that records its calls. The score of a document
/// is the number of its characters; the token count is that plus two (a
/// template stand-in). Equal lengths tie.
struct Fixture {
    recorder: Arc<Mutex<Recorder>>,
    service: RerankService,
}

impl Fixture {
    fn new() -> Self {
        let recorder = Arc::new(Mutex::new(Recorder::default()));
        let seen = recorder.clone();
        let model =
            fake_rerank::model(move |query, documents, options, is_cancelled, scores, error| {
                let during = {
                    let mut r = seen.lock().unwrap();
                    r.calls += 1;
                    r.query = fake_rerank::text(query);
                    r.query_input = query.clone();
                    r.documents = documents.iter().map(fake_rerank::text).collect();
                    r.inputs = documents.to_vec();
                    r.options = options.clone();
                    r.during.clone()
                };
                if let Some(during) = during {
                    during();
                }
                if is_cancelled.is_some_and(|cancelled| cancelled()) {
                    return RerankStatus::Cancelled;
                }
                let r = seen.lock().unwrap();
                if r.status != RerankStatus::Ok {
                    *error = "stub runner status".into();
                    scores.failed_index = r.failed_index;
                    return r.status;
                }
                for document in &r.documents {
                    scores.scores.push(document.len() as f32);
                    scores.token_counts.push(document.len() + 2);
                }
                if let Some(corrupt) = r.corrupt {
                    corrupt(scores);
                }
                RerankStatus::Ok
            });
        Self {
            recorder,
            service: RerankService::new(model, options("rerank-test", &["rerank-alias"])),
        }
    }

    fn with_service(service: RerankService) -> Self {
        Self { recorder: Arc::new(Mutex::new(Recorder::default())), service }
    }

    fn recorder(&self) -> std::sync::MutexGuard<'_, Recorder> {
        self.recorder.lock().unwrap()
    }

    fn post_cancel(&self, path: &str, body: &str, cancelled: Cancel) -> HttpResponse {
        handle_rerank_api_request(
            &HttpRequest {
                method: "POST".into(),
                path: path.into(),
                body: body.as_bytes().to_vec(),
                is_cancelled: cancelled,
                ..HttpRequest::default()
            },
            &self.service,
        )
    }

    fn post(&self, path: &str, body: &str) -> HttpResponse {
        self.post_cancel(path, body, None)
    }
}

fn body(response: &HttpResponse) -> String {
    String::from_utf8_lossy(&response.body).into_owned()
}

fn parse(response: &HttpResponse) -> Value {
    json::parse(&response.body)
        .unwrap_or_else(|e| panic!("response is not JSON: {}: {}", e.message(), body(response)))
}

fn error_code(response: &HttpResponse) -> String {
    let root = parse(response);
    let error = root.find("error").filter(|error| error.is_object());
    error.unwrap_or_else(|| panic!("error envelope: {}", body(response))).member_str("code", "")
}

fn expect_error(response: &HttpResponse, status: u16, code: &str, what: &str) {
    assert_eq!(response.status, status, "{what}: {}", body(response));
    assert_eq!(error_code(response), code, "{what}: {}", body(response));
}

fn results(root: &Value) -> &[Value] {
    root.find("results").unwrap().items()
}

const DOCS: &str = r#"["a","abcd","ab","abc"]"#;

#[test]
fn paths() {
    for path in ["/v1/rerank", "/v1/reranking", "/rerank", "/reranking", "/v2/rerank"] {
        assert!(is_rerank_api_path(path), "{path}");
    }
    assert!(!is_rerank_api_path("/v1/embeddings"), "other path");
    assert!(!is_rerank_api_path("/v1/rerank/"), "trailing slash");
    let fixture = Fixture::new();
    let get =
        HttpRequest { method: "GET".into(), path: "/v1/rerank".into(), ..HttpRequest::default() };
    expect_error(
        &handle_rerank_api_request(&get, &fixture.service),
        405,
        "method_not_allowed",
        "GET",
    );
}

#[test]
fn jina_form() {
    for path in ["/v1/rerank", "/v1/reranking", "/rerank", "/reranking", "/v2/rerank"] {
        let fixture = Fixture::new();
        let response = fixture
            .post(path, &format!(r#"{{"model":"rerank-test","query":"q","documents":{DOCS}}}"#));
        assert_eq!(response.status, 200, "{path}");
        let root = parse(&response);
        assert_eq!(root.member_str("model", ""), "rerank-test");
        assert_eq!(root.member_str("object", ""), "list");
        let usage = root.find("usage").unwrap();
        // 3 + 6 + 4 + 5 tokens for the documents of length 1, 4, 2 and 3.
        assert_eq!(usage.member_size("prompt_tokens", 0), 3 + 6 + 4 + 5);
        assert_eq!(usage.member_size("total_tokens", 0), 3 + 6 + 4 + 5);
        let results = results(&root);
        assert_eq!(results.len(), 4);
        for (item, expected) in results.iter().zip([1, 3, 2, 0]) {
            assert_eq!(item.member_size("index", 99), expected, "sorted index");
            assert!(item.find("relevance_score").is_some());
            assert!(item.find("score").is_none(), "no TEI score key");
            assert!(item.find("text").is_none(), "no text");
        }
        assert_eq!(results[0].member_double("relevance_score", -1.0), 4.0);
        let r = fixture.recorder();
        assert_eq!(r.calls, 1, "one runner call for the request");
        assert_eq!(r.query, "q", "query passed once");
        assert_eq!(r.documents.len(), 4, "whole request passed");
        assert!(!response.headers.is_empty());
    }
}

#[test]
fn jina_without_model_names_the_served_model() {
    let fixture = Fixture::new();
    let response = fixture.post("/v1/rerank", &format!(r#"{{"query":"q","documents":{DOCS}}}"#));
    assert_eq!(response.status, 200);
    assert_eq!(parse(&response).member_str("model", ""), "rerank-test");
}

#[test]
fn top_n() {
    let fixture = Fixture::new();
    let run = |top_n: &str| {
        fixture
            .post("/v1/rerank", &format!(r#"{{"query":"q","documents":{DOCS},"top_n":{top_n}}}"#))
    };
    let root = parse(&run("2"));
    let items = results(&root);
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].member_size("index", 99), 1, "best first");
    assert_eq!(items[1].member_size("index", 99), 3, "second");
    // Usage counts every scored document, not just the returned ones.
    assert_eq!(root.find("usage").unwrap().member_size("prompt_tokens", 0), 18);
    assert_eq!(results(&parse(&run("0"))).len(), 0, "top_n 0 is empty");
    assert_eq!(results(&parse(&run("99"))).len(), 4, "top_n above count");
    expect_error(&run("-1"), 400, "invalid_top_n", "negative top_n");
    expect_error(&run("1.5"), 400, "invalid_parameter_type", "fractional top_n");
    expect_error(&run("\"2\""), 400, "invalid_parameter_type", "string top_n");
    assert!(body(&run("-1")).contains("must be >= 0"), "llama.cpp message");
}

#[test]
fn ties_keep_input_order() {
    let fixture = Fixture::new();
    let root =
        parse(&fixture.post("/v1/rerank", r#"{"query":"q","documents":["bb","a","cc","dd","e"]}"#));
    let order: Vec<usize> =
        results(&root).iter().map(|item| item.member_size("index", 99)).collect();
    assert_eq!(order, [0, 2, 3, 1, 4]);
}

#[test]
fn tei_form() {
    let fixture = Fixture::new();
    let response = fixture.post("/rerank", &format!(r#"{{"query":"q","texts":{DOCS}}}"#));
    assert_eq!(response.status, 200);
    let root = parse(&response);
    assert!(root.is_array() && root.len() == 4, "bare array");
    for (item, expected) in root.items().iter().zip([1, 3, 2, 0]) {
        assert_eq!(item.member_size("index", 99), expected, "tei order");
        assert!(item.find("score").is_some());
        assert!(item.find("relevance_score").is_none(), "no Jina key");
        assert!(item.find("text").is_none(), "no text by default");
    }
    assert!(!body(&response).contains("usage"), "no usage");

    let with_text = parse(&fixture.post(
        "/rerank",
        &format!(r#"{{"query":"q","return_text":true,"top_n":2,"texts":{DOCS}}}"#),
    ));
    assert_eq!(with_text.len(), 2, "tei top_n");
    assert_eq!(with_text.items()[0].member_str("text", ""), "abcd");
    assert_eq!(with_text.items()[1].member_str("text", ""), "abc");

    // `return_text` is read in the TEI form only.
    let jina = parse(
        &fixture
            .post("/rerank", &format!(r#"{{"query":"q","return_text":true,"documents":{DOCS}}}"#)),
    );
    assert!(results(&jina)[0].find("text").is_none(), "return_text ignored in Jina form");
    expect_error(
        &fixture.post("/rerank", r#"{"query":"q","texts":["a"],"return_text":1}"#),
        400,
        "invalid_parameter_type",
        "return_text type",
    );
    // `texts` selects the TEI form even beside `documents`, which is the
    // list read when both are present, as in llama.cpp.
    let both =
        parse(&fixture.post("/rerank", r#"{"query":"q","texts":["a","bb"],"documents":["ccc"]}"#));
    assert!(both.is_array(), "texts selects the TEI form");
}

#[test]
fn object_forms() {
    let fixture = Fixture::new();
    let response = fixture
        .post("/v1/rerank", r#"{"query":{"text":"find it"},"documents":[{"text":"abc"},"d"]}"#);
    assert_eq!(response.status, 200);
    let r = fixture.recorder();
    assert_eq!(r.query, "find it");
    assert_eq!(r.documents[0], "abc");
}

fn is(part: &EmbeddingPart, kind: EmbeddingPartType, value: &str) -> bool {
    part.kind == kind && part.value == value
}

#[test]
fn content_parts() {
    // The typed parts `/v1/embeddings` takes reach the model in order.
    let fixture = Fixture::new();
    let response = fixture.post(
        "/v1/rerank",
        concat!(
            r#"{"query":{"content":[{"type":"text","text":"a red car"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]},"#,
            r#""documents":["plain",{"text":"obj"},"#,
            r#"{"content":[{"type":"input_video","input_video":{"url":"https://example.com/v.mp4"}},{"type":"text","text":"clip"}]},"#,
            r#"{"content":[{"type":"input_video","input_video":{"data":"AAAA"}}]}]}"#
        ),
    );
    assert_eq!(response.status, 200, "{}", body(&response));
    {
        let r = fixture.recorder();
        let query = &r.query_input.content;
        assert!(
            query.len() == 2
                && is(&query[0], EmbeddingPartType::Text, "a red car")
                && is(&query[1], EmbeddingPartType::Image, "data:image/png;base64,AAAA"),
            "query parts"
        );
        let inputs = &r.inputs;
        assert_eq!(inputs.len(), 4);
        assert!(
            inputs[0].content.len() == 1
                && is(&inputs[0].content[0], EmbeddingPartType::Text, "plain"),
            "a string is one text part"
        );
        assert!(
            inputs[1].content.len() == 1 && inputs[1].content[0].value == "obj",
            "a text object is one text part"
        );
        assert!(
            inputs[2].content.len() == 2
                && is(&inputs[2].content[0], EmbeddingPartType::Video, "https://example.com/v.mp4")
                && inputs[2].content[1].kind == EmbeddingPartType::Text,
            "video url then text, in order"
        );
        assert!(
            inputs[3].content.len() == 1
                && is(&inputs[3].content[0], EmbeddingPartType::Video, "AAAA"),
            "video data"
        );
    }
    // TEI's `return_text` returns a document's text parts.
    let tei = parse(&fixture.post(
        "/rerank",
        r#"{"query":"q","texts":[{"content":[{"type":"text","text":"ab"},{"type":"image_url","image_url":{"url":"x"}},{"type":"text","text":"c"}]}],"return_text":true}"#,
    ));
    assert!(
        tei.is_array() && tei.items()[0].member_str("text", "") == "abc",
        "return_text joins text parts"
    );
}

#[test]
fn llama_server_object_form() {
    // llama-server's `{"text", "image"}` objects: strings or arrays, the
    // images after the text; raw base64 becomes a data URL.
    let fixture = Fixture::new();
    let response = fixture.post(
        "/v1/rerank",
        concat!(
            r#"{"query":{"text":["a ","car"],"image":"https://example.com/q.png"},"#,
            r#""documents":[{"image":["AAAA","data:image/png;base64,BBBB"],"text":"t"},{"image":"CCCC"}]}"#
        ),
    );
    assert_eq!(response.status, 200, "{}", body(&response));
    let r = fixture.recorder();
    let query = &r.query_input.content;
    assert!(
        query.len() == 3
            && query[0].value == "a "
            && query[1].value == "car"
            && is(&query[2], EmbeddingPartType::Image, "https://example.com/q.png"),
        "query text then image"
    );
    let first = &r.inputs[0].content;
    assert!(
        first.len() == 3
            && is(&first[0], EmbeddingPartType::Text, "t")
            && first[1].value == "data:image/jpeg;base64,AAAA"
            && first[2].value == "data:image/png;base64,BBBB",
        "text before images, raw base64 as a data URL"
    );
    let second = &r.inputs[1].content;
    assert!(
        second.len() == 1 && second[0].kind == EmbeddingPartType::Image,
        "an image-only document"
    );
}

#[test]
fn vllm_and_audio_parts() {
    // vLLM's `video_url` and embeddings' `input_audio` reach the model,
    // which decides whether it scores them.
    let fixture = Fixture::new();
    let response = fixture.post(
        "/v1/rerank",
        concat!(
            r#"{"query":"q","documents":[{"content":[{"type":"video_url","video_url":{"url":"https://example.com/v.mp4"}}]},"#,
            r#"{"content":[{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}]}]}"#
        ),
    );
    assert_eq!(response.status, 200, "{}", body(&response));
    let r = fixture.recorder();
    assert!(
        r.inputs[0].content.len() == 1
            && is(&r.inputs[0].content[0], EmbeddingPartType::Video, "https://example.com/v.mp4"),
        "video_url"
    );
    assert!(
        r.inputs[1].content.len() == 1
            && is(&r.inputs[1].content[0], EmbeddingPartType::Audio, "AAAA"),
        "input_audio"
    );
}

#[test]
fn return_documents() {
    let fixture = Fixture::new();
    let root = parse(&fixture.post(
        "/v1/rerank",
        r#"{"query":"q","return_documents":true,"top_n":2,"documents":["a",{"text":"abc"},{"content":[{"type":"text","text":"ab"}]}]}"#,
    ));
    let items = results(&root);
    assert_eq!(items.len(), 2, "top_n with documents");
    let best = items[0].find("document").unwrap();
    assert!(
        best.member_str("text", "") == "abc" && best.len() == 1,
        "an object comes back as sent"
    );
    assert!(
        items[1].find("document").unwrap().find("content").is_some(),
        "content objects come back as sent"
    );
    let strings = parse(
        &fixture.post("/v1/rerank", r#"{"query":"q","return_documents":true,"documents":["xy"]}"#),
    );
    assert_eq!(
        results(&strings)[0].find("document").unwrap().member_str("text", ""),
        "xy",
        "a string comes back as {{text}}"
    );
    let off = parse(
        &fixture.post("/v1/rerank", r#"{"query":"q","return_documents":false,"documents":["a"]}"#),
    );
    assert!(results(&off)[0].find("document").is_none(), "no documents when false");
    let plain = parse(&fixture.post("/v1/rerank", r#"{"query":"q","documents":["a"]}"#));
    assert!(results(&plain)[0].find("document").is_none(), "no documents by default");
    let tei =
        parse(&fixture.post("/rerank", r#"{"query":"q","return_documents":true,"texts":["a"]}"#));
    assert!(
        tei.items()[0].find("document").is_none(),
        "return_documents is read in the Jina form only"
    );
    expect_error(
        &fixture.post("/v1/rerank", r#"{"query":"q","return_documents":1,"documents":["a"]}"#),
        400,
        "invalid_parameter_type",
        "return_documents type",
    );
}

#[test]
fn content_part_errors() {
    let fixture = Fixture::new();
    let cases = [
        (r#"{"content":[]}"#, "invalid_parameter_type"),
        (r#"{"content":"text"}"#, "invalid_parameter_type"),
        (r#"{"content":[{"type":"text","text":"a"}],"text":"a"}"#, "invalid_parameter_type"),
        (r#"{"content":["a"]}"#, "invalid_parameter_type"),
        (r#"{"content":[{"type":"text"}]}"#, "invalid_parameter_type"),
        (r#"{"content":[{"type":"text","text":"a","extra":1}]}"#, "invalid_parameter_type"),
        (r#"{"content":[{"type":"image_url","image_url":{}}]}"#, "invalid_parameter_type"),
        (r#"{"content":[{"type":"image_url","image_url":{"url":""}}]}"#, "invalid_parameter_type"),
        (r#"{"content":[{"type":"image_url","image_url":"x"}]}"#, "invalid_parameter_type"),
        (
            r#"{"content":[{"type":"input_video","input_video":{"data":""}}]}"#,
            "invalid_parameter_type",
        ),
        (
            r#"{"content":[{"type":"input_video","input_video":{"url":"x","fps":1}}]}"#,
            "invalid_parameter_type",
        ),
        (
            r#"{"content":[{"type":"input_audio","input_audio":{"data":""}}]}"#,
            "invalid_parameter_type",
        ),
        (
            r#"{"content":[{"type":"input_audio","input_audio":{"data":"x","rate":1}}]}"#,
            "invalid_parameter_type",
        ),
        (r#"{"content":[{"type":"video_url","video_url":{"url":""}}]}"#, "invalid_parameter_type"),
        (
            r#"{"content":[{"type":"video_url","video_url":{"url":"x","fps":1}}]}"#,
            "invalid_parameter_type",
        ),
        (r#"{"content":[{"type":"text","text":"a"}],"image":"x"}"#, "invalid_parameter_type"),
        (r#"{"text":["a",1]}"#, "invalid_parameter_type"),
        (r#"{"text":[]}"#, "invalid_parameter_type"),
        (r#"{"text":3}"#, "invalid_parameter_type"),
        (r#"{"image":""}"#, "invalid_parameter_type"),
        (r#"{"image":[]}"#, "invalid_parameter_type"),
        (r#"{"image":["x",""]}"#, "invalid_parameter_type"),
        (r#"{}"#, "invalid_parameter_type"),
        (r#"{"content":[{"type":"other"}]}"#, "unsupported_input"),
        (r#"{"content":[{"type":"text","text":""}]}"#, "empty_input"),
    ];
    for (item, code) in cases {
        let response =
            fixture.post("/v1/rerank", &format!(r#"{{"query":"q","documents":[{item}]}}"#));
        expect_error(&response, 400, code, item);
    }
    expect_error(
        &fixture.post(
            "/v1/rerank",
            r#"{"query":{"content":[{"type":"text","text":""}]},"documents":["a"]}"#,
        ),
        400,
        "empty_input",
        "empty query content",
    );
    assert_eq!(fixture.recorder().calls, 0, "a rejected request never reaches the model");
}

#[test]
fn unsupported_parts_are_rejected() {
    // A text-only model turns an image part away; the client sees a 400.
    let model = fake_rerank::model(|query, documents, _, _, scores, error| {
        let text_only = |input: &RerankInput| {
            input.content.iter().all(|part| part.kind == EmbeddingPartType::Text)
        };
        if !text_only(query) || !documents.iter().all(text_only) {
            *error = "text-only scores text only, not image parts".into();
            return RerankStatus::UnsupportedInput;
        }
        scores.scores = vec![1.0; documents.len()];
        scores.token_counts = vec![1; documents.len()];
        RerankStatus::Ok
    });
    let fixture = Fixture::with_service(RerankService::new(model, options("text-only", &[])));
    let response = fixture.post(
        "/v1/rerank",
        r#"{"query":"q","documents":["a",{"content":[{"type":"image_url","image_url":{"url":"x"}}]}]}"#,
    );
    expect_error(&response, 400, "unsupported_input", "image for a text model");
    assert!(body(&response).contains("image parts"), "the model's message reaches the client");
    assert_eq!(fixture.post("/v1/rerank", r#"{"query":"q","documents":["a"]}"#).status, 200);
    let text = fixture.service.render_metrics();
    assert!(text.contains("gufo_rerank_requests_total{status=\"invalid\"} 1"), "{text}");
}

#[test]
fn null_members_are_ignored() {
    // As in llama.cpp, a null `image` is no image.
    let fixture = Fixture::new();
    let response = fixture.post(
        "/v1/rerank",
        r#"{"query":{"text":"q","image":null},"documents":[{"text":"a","image":null,"other":null}]}"#,
    );
    assert_eq!(response.status, 200, "{}", body(&response));
    assert_eq!(fixture.recorder().query, "q");
}

#[test]
fn request_errors() {
    let fixture = Fixture::new();
    let post = |body: &str| fixture.post("/v1/rerank", body);
    expect_error(&post("{"), 400, "parse_error", "bad JSON");
    expect_error(&post("[]"), 400, "invalid_request_body", "array body");
    expect_error(&post(r#"{"documents":["a"]}"#), 400, "missing_query", "no query");
    expect_error(&post(r#"{"query":null,"documents":["a"]}"#), 400, "missing_query", "null query");
    expect_error(&post(r#"{"query":"","documents":["a"]}"#), 400, "empty_query", "empty query");
    expect_error(
        &post(r#"{"query":3,"documents":["a"]}"#),
        400,
        "invalid_parameter_type",
        "number",
    );
    expect_error(&post(r#"{"query":"q"}"#), 400, "invalid_documents", "no documents");
    expect_error(&post(r#"{"query":"q","documents":[]}"#), 400, "invalid_documents", "empty");
    expect_error(&post(r#"{"query":"q","texts":[]}"#), 400, "invalid_documents", "empty texts");
    expect_error(&post(r#"{"query":"q","documents":"a"}"#), 400, "invalid_documents", "not array");
    expect_error(
        &post(r#"{"query":"q","documents":[1]}"#),
        400,
        "invalid_parameter_type",
        "number",
    );
    expect_error(
        &post(r#"{"query":"q","documents":["a",null]}"#),
        400,
        "invalid_parameter_type",
        "null document",
    );
    for member in [r#""video":"x""#, r#""fps":1"#, r#""max_frames":4"#, r#""other":1"#] {
        expect_error(
            &post(&format!(r#"{{"query":"q","documents":[{{"text":"a",{member}}}]}}"#)),
            400,
            "unsupported_input",
            &format!("document {member}"),
        );
        expect_error(
            &post(&format!(r#"{{"query":{{"text":"q",{member}}},"documents":["a"]}}"#)),
            400,
            "unsupported_input",
            &format!("query {member}"),
        );
    }
    expect_error(
        &post(r#"{"query":"q","documents":["a"],"instruction":1}"#),
        400,
        "invalid_parameter_type",
        "instruction type",
    );
    expect_error(
        &post(r#"{"query":"q","documents":["a"],"truncate":"yes"}"#),
        400,
        "invalid_parameter_type",
        "truncate type",
    );
    assert_eq!(fixture.recorder().calls, 0, "a rejected request never reaches the model");
}

#[test]
fn document_cap() {
    let fixture = Fixture::new();
    const { assert!(MAX_DOCUMENTS > 40 * 10, "cap far above a 40-chunk search") };
    let build = |count: usize| {
        format!(r#"{{"query":"q","documents":[{}]}}"#, vec!["\"x\""; count].join(","))
    };
    let at_cap = fixture.post("/v1/rerank", &build(MAX_DOCUMENTS));
    assert_eq!(at_cap.status, 200, "request at the cap");
    assert_eq!(results(&parse(&at_cap)).len(), MAX_DOCUMENTS, "all results");
    expect_error(
        &fixture.post("/v1/rerank", &build(MAX_DOCUMENTS + 1)),
        400,
        "too_many_documents",
        "above the cap",
    );
}

#[test]
fn model_name() {
    let fixture = Fixture::new();
    let tail = r#","query":"q","documents":["a"]}"#;
    expect_error(
        &fixture.post("/v1/rerank", &format!(r#"{{"model":"other"{tail}"#)),
        404,
        "model_not_found",
        "other model",
    );
    expect_error(
        &fixture.post("/v1/rerank", &format!(r#"{{"model":3{tail}"#)),
        400,
        "invalid_parameter_type",
        "model type",
    );
    let aliased = fixture.post("/v1/rerank", &format!(r#"{{"model":"rerank-alias"{tail}"#));
    assert_eq!(aliased.status, 200, "alias accepted");
    assert_eq!(parse(&aliased).member_str("model", ""), "rerank-test", "the primary name stays");
    assert!(fixture.service.serves_model("rerank-test"));
    assert!(!fixture.service.serves_model("rerank"));
}

#[test]
fn request_options_reach_the_model() {
    let fixture = Fixture::new();
    let response = fixture.post(
        "/v1/rerank",
        r#"{"query":"q","documents":["a"],"instruction":"Judge relevance","truncate":true}"#,
    );
    assert_eq!(response.status, 200);
    {
        let r = fixture.recorder();
        assert_eq!(r.options.instruction, "Judge relevance");
        assert!(r.options.truncate);
    }
    assert_eq!(fixture.post("/v1/rerank", r#"{"query":"q","documents":["a"]}"#).status, 200);
    let r = fixture.recorder();
    assert!(r.options.instruction.is_empty(), "default instruction");
    assert!(!r.options.truncate, "default truncate");
}

#[test]
fn status_mapping() {
    let fixture = Fixture::new();
    let request = r#"{"query":"q","documents":["a","b"]}"#;
    for (status, http, code) in [
        (RerankStatus::Cancelled, 499, "cancelled"),
        (RerankStatus::InputTooLong, 400, "context_length_exceeded"),
        (RerankStatus::InvalidInput, 400, "invalid_input"),
        (RerankStatus::UnsupportedInput, 400, "unsupported_input"),
        (RerankStatus::Failed, 500, "rerank_failed"),
    ] {
        fixture.recorder().status = status;
        expect_error(&fixture.post("/v1/rerank", request), http, code, "status mapping");
    }
    fixture.recorder().status = RerankStatus::InputTooLong;
    assert!(body(&fixture.post("/v1/rerank", request)).contains("document at index 1"));
    // An index outside the request is not repeated to the client.
    fixture.recorder().failed_index = 99;
    let stray = fixture.post("/v1/rerank", request);
    expect_error(&stray, 400, "context_length_exceeded", "stray failed_index");
    assert!(!body(&stray).contains("index") && !body(&stray).contains("99"), "{}", body(&stray));
    fixture.recorder().status = RerankStatus::Failed;
    assert!(body(&fixture.post("/v1/rerank", request)).contains("stub runner status"));
    assert!(!fixture.service.device_lost(), "no device loss yet");
}

#[test]
fn device_loss() {
    let fixture = Fixture::new();
    let request = r#"{"query":"q","documents":["a"]}"#;
    fixture.recorder().status = RerankStatus::DeviceLost;
    expect_error(&fixture.post("/v1/rerank", request), 503, "device_lost", "lost");
    assert!(fixture.service.device_lost(), "the service stays lost");
    let calls = fixture.recorder().calls;
    fixture.recorder().status = RerankStatus::Ok;
    expect_error(&fixture.post("/v1/rerank", request), 503, "device_lost", "still lost");
    assert_eq!(fixture.recorder().calls, calls, "a lost device runs no more work");
}

#[test]
fn cancellation() {
    let request = r#"{"query":"q","documents":["a"]}"#;
    {
        // Cancelled before the model starts: the model is never called.
        let fixture = Fixture::new();
        let response = fixture.post_cancel("/v1/rerank", request, Some(Arc::new(|| true)));
        expect_error(&response, 499, "cancelled", "cancelled up front");
        assert_eq!(fixture.recorder().calls, 0, "model not called");
    }
    {
        // The model sees the cancellation the host forwards.
        let fixture = Fixture::new();
        let cancel = Arc::new(AtomicBool::new(false));
        let set = cancel.clone();
        fixture.recorder().during = Some(Arc::new(move || set.store(true, Ordering::SeqCst)));
        let response = fixture.post_cancel(
            "/v1/rerank",
            request,
            Some(Arc::new(move || cancel.load(Ordering::SeqCst))),
        );
        expect_error(&response, 499, "cancelled", "cancelled mid-run");
        assert_eq!(fixture.recorder().calls, 1, "model called once");
    }
    {
        // A request cancelled after its scores arrive is still cancelled.
        let cancel = Arc::new(AtomicBool::new(false));
        let set = cancel.clone();
        let model = fake_rerank::model(move |_, documents, _, _, scores, _| {
            scores.scores = vec![1.0; documents.len()];
            scores.token_counts = vec![3; documents.len()];
            set.store(true, Ordering::SeqCst);
            RerankStatus::Ok
        });
        let fixture = Fixture::with_service(RerankService::new(model, options("rerank-test", &[])));
        let response = fixture.post_cancel(
            "/v1/rerank",
            request,
            Some(Arc::new(move || cancel.load(Ordering::SeqCst))),
        );
        expect_error(&response, 499, "cancelled", "cancelled after run");
    }
}

#[test]
fn model_result_checks() {
    let request = r#"{"query":"q","documents":["a","b"]}"#;
    let corruptions: [(Corrupt, &str); 3] = [
        (|scores| _ = scores.scores.pop(), "short scores"),
        (|scores| scores.token_counts.clear(), "missing token counts"),
        (|scores| scores.scores[1] = f32::NAN, "NaN score"),
    ];
    for (corrupt, what) in corruptions {
        let fixture = Fixture::new();
        fixture.recorder().corrupt = Some(corrupt);
        expect_error(&fixture.post("/v1/rerank", request), 500, "rerank_failed", what);
    }
}

#[test]
fn metrics() {
    let fixture = Fixture::new();
    assert_eq!(fixture.post("/v1/rerank", r#"{"query":"q","documents":["a","bb"]}"#).status, 200);
    assert_eq!(fixture.post("/v1/rerank", r#"{"query":"q","documents":[]}"#).status, 400);
    fixture.recorder().status = RerankStatus::InputTooLong;
    assert_eq!(fixture.post("/v1/rerank", r#"{"query":"q","documents":["a"]}"#).status, 400);
    let text = fixture.service.render_metrics();
    for line in [
        "gufo_rerank_requests_total{status=\"ok\"} 1",
        "gufo_rerank_requests_total{status=\"invalid\"} 1",
        "gufo_rerank_documents_total 3",
        "gufo_rerank_input_tokens_total 7",
        "gufo_rerank_request_seconds_count 2",
        "gufo_rerank_requests_in_flight 0",
    ] {
        assert!(text.contains(line), "{line}: {text}");
    }
}

#[test]
fn score_text() {
    // Scores are written as the shortest text that reads back to the same
    // float.
    let model = fake_rerank::model(|_, documents, _, _, scores, _| {
        scores.scores = vec![0.1, -2.5, 1.0];
        scores.token_counts = vec![1; documents.len()];
        RerankStatus::Ok
    });
    let fixture = Fixture::with_service(RerankService::new(model, options("m", &[])));
    let response = fixture.post("/rerank", r#"{"query":"q","texts":["a","b","c"]}"#);
    assert_eq!(
        body(&response),
        r#"[{"index":2,"score":1},{"index":0,"score":0.1},{"index":1,"score":-2.5}]"#
    );
}

// A provider the host opens serves requests, and the service passes it the
// model root (`TestProviderRegistration`; the registry itself is Gufo's
// extension loader, which rusty-gufo does not build: the binary lists its
// providers).

static PROVIDER_ROOT: Mutex<String> = Mutex::new(String::new());

fn provider_probe(root: &Path) -> bool {
    root.to_string_lossy().ends_with("rerank-provider-model")
}

fn provider_create(root: &Path) -> Result<Box<dyn RerankModel>, String> {
    *PROVIDER_ROOT.lock().unwrap() = root.to_string_lossy().into_owned();
    if root.to_string_lossy().ends_with("fail") {
        return Err("cannot load".into());
    }
    Ok(fake_rerank::named("provider-model", |_, documents, _, _, scores, error| {
        for document in documents {
            if document.content.iter().any(|part| part.kind != EmbeddingPartType::Text) {
                *error = "this reranker scores text only, not image parts".into();
                return RerankStatus::UnsupportedInput;
            }
            scores.scores.push(fake_rerank::text(document).len() as f32);
            scores.token_counts.push(1);
        }
        RerankStatus::Ok
    }))
}

const PROVIDERS: &[RerankProvider] = &[RerankProvider {
    id: "test-reranker",
    probe: provider_probe,
    resolve: |_| Ok(()),
    create: provider_create,
}];

fn root(path: &str) -> RerankServiceOptions {
    RerankServiceOptions { model_root: path.into(), ..RerankServiceOptions::default() }
}

#[test]
fn provider_services() {
    let service = RerankService::open(PROVIDERS, root("/models/rerank-provider-model"));
    assert!(service.ready(), "provider service ready: {}", service.initialization_error());
    assert_eq!(
        *PROVIDER_ROOT.lock().unwrap(),
        "/models/rerank-provider-model",
        "model root passed"
    );
    assert_eq!(service.model_id(), "provider-model", "the model names itself");
    assert_eq!(service.backend_name(), "extension");
    let mut scores = RerankScores::default();
    let mut error = String::new();
    let defaults = RerankRequestOptions::default();
    let status = service.rerank(
        &text_input("q"),
        &text_inputs(&["a", "bbb"]),
        None,
        &mut scores,
        &mut error,
        &defaults,
    );
    assert_eq!(status, RerankStatus::Ok);
    assert!(scores.scores.len() == 2 && scores.scores[1] == 3.0, "provider scores");
    let mut image = text_input("caption");
    image.content.push(EmbeddingPart { kind: EmbeddingPartType::Image, value: "x".into() });
    let status =
        service.rerank(&text_input("q"), &[image], None, &mut scores, &mut error, &defaults);
    assert!(
        status == RerankStatus::UnsupportedInput && error.contains("image"),
        "a text provider rejects an image part: {error}"
    );

    let named = RerankService::open(
        PROVIDERS,
        RerankServiceOptions { model_id: "chosen".into(), ..root("/models/rerank-provider-model") },
    );
    assert_eq!(named.model_id(), "chosen", "served name wins");

    let unknown = RerankService::open(PROVIDERS, root("/models/elsewhere"));
    assert!(!unknown.ready(), "no provider, not ready");
    assert_eq!(
        unknown.initialization_error(),
        "rerank provider not available for model: /models/elsewhere"
    );
    let mut none = RerankScores::default();
    let status = unknown.rerank(
        &text_input("q"),
        &text_inputs(&["a"]),
        None,
        &mut none,
        &mut error,
        &defaults,
    );
    assert_eq!(status, RerankStatus::Failed, "a service that is not ready fails");
}

#[test]
fn provider_failures_name_their_stage() {
    let incomplete: &[RerankProvider] = &[RerankProvider {
        resolve: |_| Err("missing tokenizer.json in /m/rerank-provider-model".into()),
        ..PROVIDERS[0]
    }];
    let service = RerankService::open(incomplete, root("/m/rerank-provider-model"));
    assert!(!service.ready());
    assert_eq!(
        service.initialization_error(),
        "rerank model artifacts are incomplete: missing tokenizer.json in /m/rerank-provider-model"
    );
    let failing: &[RerankProvider] = &[RerankProvider { probe: |_| true, ..PROVIDERS[0] }];
    let service = RerankService::open(failing, root("/m/fail"));
    assert_eq!(service.initialization_error(), "rerank model failed to load: cannot load");
    // The directory names a model that names none.
    let anonymous: &[RerankProvider] = &[RerankProvider {
        probe: |_| true,
        create: |_| Ok(fake_rerank::by_size()),
        ..PROVIDERS[0]
    }];
    assert_eq!(RerankService::open(anonymous, root("/m/my-ranker")).model_id(), "my-ranker");
    let empty = RerankService::open(anonymous, root(""));
    assert_eq!(empty.initialization_error(), "rerank provider not available for model: ");
}
