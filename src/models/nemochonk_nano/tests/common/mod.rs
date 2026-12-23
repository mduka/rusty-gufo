//! Shared helpers of the text tests (`tests/text/nemochonk_text_test.cpp`):
//! the render goldens as the renderer's input, and the checks that run on a
//! small generated vocabulary and on the released one.

#![allow(dead_code, clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::sync::OnceLock;

use gufo_core::text::{ChatMessage, ChatRequest, ChatRole, ImagePart};
use gufo_nemochonk_nano::text::chat_template::{
    Content, ContentPart, ImageTokens, Message, PromptTokens, RenderOptions, ToolCall, render_chat,
    tokenize,
};
use gufo_nemochonk_nano::text::gguf_meta::TokenizerData;
use gufo_nemochonk_nano::text::gufo_adapter;
use gufo_nemochonk_nano::text::json::{self, Value};
use gufo_nemochonk_nano::text::tokenizer::Tokenizer;

/// A case of `fixtures/nemochonk_render_cases.json`.
pub struct RenderCase {
    pub name: String,
    pub messages: Vec<Message>,
    pub tools: Vec<Value>,
    pub options: RenderOptions,
    /// The template's text, or its error.
    pub expected: Result<String, String>,
    /// The text's tokens equal the rendered items' tokens.
    pub tokenize: bool,
}

/// A string member; empty when absent (`Str`).
fn string(value: &Value, key: &str) -> String {
    value.find(key).filter(|v| v.is_string()).map(Value::str).unwrap_or_default().to_owned()
}

/// A golden's message dictionary as the renderer's input (`ToMessage`).
fn message(m: &Value) -> Message {
    let part = |part: &Value| match string(part, "type").as_str() {
        "text" => ContentPart::Text(string(part, "text")),
        "thinking" => ContentPart::Thinking {
            text: string(part, "thinking"),
            closed: part.find("closed").is_none_or(Value::truthy),
        },
        "image" | "image_url" | "media_marker" => ContentPart::Image(None),
        _ => ContentPart::Other,
    };
    let call = |call: &Value| {
        let function = call.find("function").unwrap();
        ToolCall {
            id: string(call, "id"),
            name: string(function, "name"),
            arguments: function.find("arguments").cloned().unwrap_or_default(),
        }
    };
    let mut reasoning = string(m, "reasoning_content");
    if reasoning.is_empty() {
        reasoning = string(m, "reasoning");
    }
    Message {
        role: string(m, "role"),
        content: match m.find("content") {
            Some(Value::String(text)) => Content::Text(text.clone()),
            Some(Value::Array(parts)) => Content::Parts(parts.iter().map(part).collect()),
            None | Some(Value::Null) => Content::None,
            Some(other) => panic!("content {other:?}"),
        },
        reasoning,
        tool_call_id: string(m, "tool_call_id"),
        tool_calls: m
            .find("tool_calls")
            .map(Value::items)
            .unwrap_or_default()
            .iter()
            .map(call)
            .collect(),
        prefix: m.find("prefix").is_some_and(Value::truthy),
    }
}

pub fn render_cases() -> Vec<RenderCase> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/nemochonk_render_cases.json");
    let root = json::parse(&std::fs::read(&path).unwrap()).unwrap();
    let cases = root.find("cases").unwrap().items();
    cases
        .iter()
        .map(|c| RenderCase {
            name: string(c, "name"),
            messages: c.find("messages").unwrap().items().iter().map(message).collect(),
            tools: c.find("tools").map(Value::items).unwrap_or_default().to_vec(),
            options: RenderOptions {
                reasoning_effort: c
                    .find("reasoning_effort")
                    .filter(|effort| effort.is_string())
                    .map(|effort| effort.str().to_owned()),
                response_format: c
                    .find("response_format")
                    .filter(|format| **format != Value::Null)
                    .cloned(),
            },
            expected: match c.find("error") {
                Some(error) => Err(error.str().to_owned()),
                None => Ok(string(c, "expected")),
            },
            tokenize: c.find("tokenize").is_some_and(Value::truthy),
        })
        .collect()
}

/// The rendered items' tokens equal the encoding of the jinja2 output with
/// special-token parsing (`TestRender` with a tokenizer). Returns how many
/// cases it checked.
pub fn check_render_tokens(tok: &Tokenizer) -> usize {
    let cases = render_cases();
    let tokenized = cases.iter().filter(|case| case.tokenize && case.expected.is_ok());
    tokenized
        .map(|case| {
            let rendered = render_chat(&case.messages, &case.tools, &case.options).unwrap();
            let prompt = tokenize(tok, &rendered, &[]).unwrap();
            let want = tok.encode(case.expected.as_ref().unwrap().as_bytes(), true);
            assert_eq!(prompt.ids, want, "case {}", case.name);
        })
        .count()
}

/// A message with images at `offsets` of its text.
pub fn with_images(role: ChatRole, text: &str, offsets: &[usize]) -> ChatMessage {
    let image = |&offset: &usize| ImagePart {
        offset,
        bytes: Default::default(),
        detail: Default::default(),
    };
    ChatMessage { images: offsets.iter().map(image).collect(), ..ChatMessage::new(role, text) }
}

/// Image items expand as mistral-common's `ImageEncoder` writes them, and
/// the snapshot before a following user message keeps them where it can
/// (`TestImageTokens`).
pub fn check_image_tokens(tok: &Tokenizer) {
    let id = |spelling: &str| tok.find_special(spelling.as_bytes()).unwrap();
    let (img, brk, end) = (id("[IMG]"), id("[IMG_BREAK]"), id("[IMG_END]"));
    assert_eq!((img, brk, end), (10, 12, 13));
    let grid = |cols, rows| ImageTokens { cols, rows };
    let render = |message| gufo_adapter::render(&ChatRequest::new(vec![message])).expect("renders");

    let rendered = render(with_images(ChatRole::User, "ab", &[1, 2]));
    let prompt = tokenize(tok, &rendered, &[grid(3, 2), grid(1, 1)]).unwrap();
    let [first, second] = prompt.images[..] else { panic!("{:?}", prompt.images) };
    assert_eq!((first.image, second.image), (0, 1));
    assert_eq!(prompt.ids[first.first..first.first + 8], [img, img, img, brk, img, img, img, end]);
    // "b" between them.
    assert_eq!(second.first, first.first + 8 + 1);
    assert_eq!(prompt.ids[second.first..second.first + 2], [img, end]);
    // The same prompt as text with each grid spelled out.
    let text = rendered.text().replacen("b[IMG]", "b[IMG][IMG_END]", 1).replacen(
        "a[IMG]",
        "a[IMG][IMG][IMG][IMG_BREAK][IMG][IMG][IMG][IMG_END]",
        1,
    );
    assert_eq!(prompt.ids, tok.encode(text.as_bytes(), true));

    // The stable prefix: through the turn's last image when the template
    // left it in place (a merged message keeps it there), before the turn's
    // [INST] when it moved it first (the merge moves it back), and none when
    // more than 64 tokens follow.
    let stable = |text: &str, offset| -> (PromptTokens, usize) {
        let rendered = render(with_images(ChatRole::User, text, &[offset]));
        let prompt = tokenize(tok, &rendered, &[grid(2, 2)]).unwrap();
        let first = prompt.images[0].first;
        (prompt, first)
    };
    let (kept, first) = stable("look", 0);
    assert_eq!(kept.stable_prefix_tokens, first + 6);
    let (moved, first) = stable("look", 4);
    assert_eq!(moved.stable_prefix_tokens, first - 1);
    assert_eq!(moved.ids[first - 1], id("[INST]"));
    let words: String = (0..100).map(|word| format!(" word{word}")).collect();
    let (long_tail, first) = stable(&words, 0);
    assert_eq!(long_tail.stable_prefix_tokens, 0);
    assert!(first > 0);

    // Every image needs its grid, once.
    let refusal = |grids: &[ImageTokens]| tokenize(tok, &rendered, grids).unwrap_err();
    assert_eq!(refusal(&[grid(1, 1)]), "image 1 has no token grid or appears twice");
    assert_eq!(refusal(&[grid(1, 0), grid(1, 1)]), "empty image token grid");
    let mut twice = rendered.clone();
    twice.items.extend(rendered.items);
    assert_eq!(
        tokenize(tok, &twice, &[grid(1, 1), grid(1, 1)]).unwrap_err(),
        "image 0 has no token grid or appears twice"
    );
}

/// The released vocabulary's first 20 tokens, at their ids, then the other
/// control tokens that the template writes (32 and up there).
const CONTROLS: [&str; 24] = [
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[IMG]",
    "<pad>",
    "[IMG_BREAK]",
    "[IMG_END]",
    "[PREFIX]",
    "[MIDDLE]",
    "[SUFFIX]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[TOOL_CONTENT]",
    "[ARGS]",
    "[CALL_ID]",
    "[THINK]",
    "[/THINK]",
];

/// A vocabulary of the control tokens and the 256 bytes, without merges.
pub fn byte_tokenizer() -> Tokenizer {
    // GPT-2's byte-unicode spelling: printable bytes stand for themselves,
    // the others are 256, 257, ... in order.
    let mut mapped = 256;
    let bytes = (0..=255u8).map(|byte| {
        if matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..) {
            char::from(byte)
        } else {
            mapped += 1;
            char::from_u32(mapped - 1).unwrap()
        }
        .to_string()
    });
    let settings = ["[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"];
    let controls = CONTROLS.iter().chain(&settings).map(|control| (*control).to_owned());
    let tokens: Vec<String> = controls.chain(bytes).collect();
    let is_control = |id: usize| id < CONTROLS.len() + settings.len();
    Tokenizer::new(&TokenizerData {
        model: b"gpt2",
        pre: b"tekken-num3",
        token_types: (0..tokens.len()).map(|id| if is_control(id) { 3 } else { 1 }).collect(),
        tokens: tokens.iter().map(String::as_bytes).collect(),
        eos_id: Some(2),
        ..TokenizerData::default()
    })
    .expect("byte vocabulary")
}

/// The path in the environment variable `name`. The model tests fail without
/// it, since a missing model is not a pass.
pub fn model_path(name: &str) -> PathBuf {
    std::env::var_os(name).filter(|path| !path.is_empty()).map(PathBuf::from).unwrap_or_else(|| {
        panic!("{name} must name the released GGUF: the models feature reads its header")
    })
}

/// The tokenizer of the GGUF that `GUFO_NEMOCHONK_NANO_MODEL` names, built
/// once per test binary.
pub fn tokenizer() -> &'static Tokenizer {
    static TOKENIZER: OnceLock<Tokenizer> = OnceLock::new();
    TOKENIZER.get_or_init(|| {
        let path = model_path("GUFO_NEMOCHONK_NANO_MODEL");
        Tokenizer::from_gguf_path(&path)
            .unwrap_or_else(|e| panic!("cannot load the tokenizer from {}: {e}", path.display()))
    })
}
