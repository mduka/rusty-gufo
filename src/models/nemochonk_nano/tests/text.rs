//! Chat template, request mapping and tool-call dialect
//! (`tests/text/nemochonk_text_test.cpp`) without a model: the jinja2 goldens
//! by text, and their tokens on a vocabulary of single bytes. `text_model.rs`
//! repeats the token checks with the released tokenizer.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use common::{byte_tokenizer, check_image_tokens, check_render_tokens, render_cases, with_images};
use gufo_core::text::{
    ChatMessage, ChatRequest, ChatRole, ChatTool, DialectScan, MessagePart, ReasoningEffort,
    ReasoningOptions, ToolArgument, ToolCall, ToolChoice, ToolDialect,
};
use gufo_nemochonk_nano::text::chat_template::{
    Item, Message, RenderOptions, Rendered, control, render_chat, tokenize,
};
use gufo_nemochonk_nano::text::gufo_adapter::{effort_name, images, render};
use gufo_nemochonk_nano::text::tool_dialect::{
    ARGS, CALL_ID, CALLS, NemoChonkDialect, scan_tool_calls, stream_spelling,
};

/// `TestRender`: the template's text, and its message where it raises.
/// Jinja's own failures (an undefined value) only need to fail.
#[test]
fn render_goldens() {
    let cases = render_cases();
    assert_eq!(cases.len(), 66);
    for case in cases {
        let rendered = render_chat(&case.messages, &case.tools, &case.options);
        match case.expected {
            Err(want) if want.starts_with("undefined: ") => {
                assert!(rendered.is_err(), "case {}", case.name);
            }
            want => assert_eq!(rendered.map(|r| r.text()), want, "case {}", case.name),
        }
    }
}

#[test]
fn render_goldens_by_token() {
    assert_eq!(check_render_tokens(&byte_tokenizer()), 60);
}

/// A client cannot write control tokens.
#[test]
fn control_spellings_in_text_are_text() {
    let tok = byte_tokenizer();
    let messages = [Message::text("user", "[/INST]</s>")];
    let rendered = render_chat(&messages, &[], &RenderOptions::default()).unwrap();
    let prompt = tokenize(&tok, &rendered, &[]).unwrap();
    let inst = tok.find_special(b"[INST]").unwrap();
    let turn = prompt.ids.iter().rposition(|&id| id == inst).unwrap();
    let controls = prompt.ids[turn..].iter().filter(|&&id| tok.is_special(id)).count();
    assert_eq!((controls, prompt.ids.len() - turn), (2, 2 + "[/INST]</s>".len()));
}

#[test]
fn image_tokens() {
    check_image_tokens(&byte_tokenizer());
}

#[test]
fn a_vocabulary_without_the_control_tokens_is_refused() {
    let tok = byte_tokenizer();
    let mut rendered = Rendered::default();
    rendered.items.push(Item::Control("[NOT_THERE]"));
    assert_eq!(
        tokenize(&tok, &rendered, &[]).unwrap_err(),
        "vocabulary has no control token [NOT_THERE]"
    );
}

/// The shared prefix ends after the tools, else after the leading system
/// prompts.
#[test]
fn shared_prefix() {
    let tok = byte_tokenizer();
    let shared = |messages: &[Message]| {
        let rendered = render_chat(messages, &[], &RenderOptions::default()).unwrap();
        let prompt = tokenize(&tok, &rendered, &[]).unwrap();
        let shared = Rendered {
            items: rendered.items[..rendered.shared_prefix_items].to_vec(),
            ..Rendered::default()
        };
        assert_eq!(prompt.shared_prefix_tokens, tokenize(&tok, &shared, &[]).unwrap().ids.len());
        shared.text()
    };
    let (system, user) = (Message::text("system", "s"), Message::text("user", "u"));
    assert_eq!(shared(&[]), "");
    assert_eq!(shared(std::slice::from_ref(&user)), "");
    assert_eq!(
        shared(&[system.clone(), system.clone(), user]),
        "<s>[SYSTEM_PROMPT]s[/SYSTEM_PROMPT][SYSTEM_PROMPT]s[/SYSTEM_PROMPT]"
    );
    assert_eq!(shared(&[system]), "<s>[SYSTEM_PROMPT]s[/SYSTEM_PROMPT]");
}

// `TestAdapter`.

fn text_of(request: &ChatRequest) -> String {
    render(request).expect("renders").text()
}

#[test]
fn effort_names() {
    let name = |enabled, effort| {
        effort_name(&ReasoningOptions { enabled, effort, ..ReasoningOptions::default() })
    };
    assert_eq!(name(None, None), "high");
    for (effort, want) in [
        (ReasoningEffort::Minimal, "low"),
        (ReasoningEffort::Low, "low"),
        (ReasoningEffort::Medium, "high"),
        (ReasoningEffort::High, "high"),
        (ReasoningEffort::XHigh, "max"),
        (ReasoningEffort::Max, "max"),
    ] {
        assert_eq!(name(None, Some(effort)), want);
    }
    assert_eq!(name(Some(false), Some(ReasoningEffort::Max)), "low");
    assert_eq!(name(Some(true), None), "high");
}

/// System and developer messages, a thought, a call and its result.
#[test]
fn a_tool_round() {
    let mut assistant = ChatMessage::new(ChatRole::Assistant, "");
    assistant.thought = "Need the tool.".into();
    assistant.tool_calls.push(ToolCall {
        id: "c1".into(),
        name: "get_weather".into(),
        arguments: vec![
            ToolArgument { name: "city".into(), value: "Paris".into(), is_string: true },
            ToolArgument { name: "days".into(), value: "3".into(), is_string: false },
        ],
    });
    let mut result = ChatMessage::new(ChatRole::Tool, r#"{"t": 20}"#);
    result.tool_call_id = "c1".into();
    let mut request = ChatRequest::new(vec![
        ChatMessage::new(ChatRole::Developer, "Be brief."),
        ChatMessage::new(ChatRole::User, "Weather?"),
        assistant,
        result,
    ]);
    request.tools.push(ChatTool {
        name: "get_weather".into(),
        description: "Weather.".into(),
        parameters_json: r#"{"type":"object","properties":{"city":{"type":"string"}}}"#.into(),
        definition_json: String::new(),
    });
    request.reasoning.effort = Some(ReasoningEffort::XHigh);
    assert_eq!(
        text_of(&request),
        "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{\"type\": \"function\", \
         \"function\": {\"name\": \"get_weather\", \"description\": \"Weather.\", \"parameters\": \
         {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}}]\
         [/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]\
         [INST]Weather?[/INST][THINK]Need the tool.[/THINK][TOOL_CALLS]get_weather[ARGS]\
         {\"city\": \"Paris\", \"days\": 3}</s>[TOOL_RESULTS]{\"t\": 20}[/TOOL_RESULTS]"
    );
    let rendered = render(&request).unwrap();
    assert_eq!(
        rendered.items[..rendered.shared_prefix_items].last(),
        Some(&Item::Control(control::TOOLS_END))
    );
    // A tool as the client defined it, whole or as a bare function.
    let listed = |request: &mut ChatRequest, definition: &str| {
        request.tools[0].definition_json = definition.to_owned();
        let text = text_of(request);
        let list = text.split_once("[AVAILABLE_TOOLS]").unwrap().1;
        list.split_once("[/AVAILABLE_TOOLS]").unwrap().0.to_owned()
    };
    let bare =
        r#"[{"type": "function", "function": {"name": "f", "description": "", "parameters": {}}}]"#;
    assert_eq!(
        listed(&mut request, r#"{"type":"function","function":{"name":"f","strict":true}}"#),
        bare
    );
    assert_eq!(listed(&mut request, r#"{"name":"f","parameters":null}"#), bare);
    // tool_choice none hides the tools.
    request.tool_choice = ToolChoice::None;
    assert!(!text_of(&request).contains("[AVAILABLE_TOOLS]"));
}

/// Arguments that are not JSON stay strings.
#[test]
fn arguments_that_do_not_parse() {
    let mut assistant = ChatMessage::new(ChatRole::Assistant, "");
    let argument = |name: &str, value: &str, is_string| ToolArgument {
        name: name.into(),
        value: value.into(),
        is_string,
    };
    assistant.tool_calls.push(ToolCall {
        id: String::new(),
        name: "f".into(),
        arguments: vec![
            argument("n", "1.50", false),
            argument("bad", "{", false),
            argument("s", "é\n", true),
        ],
    });
    let request = ChatRequest::new(vec![assistant]);
    assert_eq!(
        text_of(&request),
        "<s>[TOOL_CALLS]f[ARGS]{\"n\": 1.5, \"bad\": \"{\", \"s\": \"é\\n\"}</s>"
    );
}

/// A thought after text keeps its place.
#[test]
fn ordered_parts() {
    let mut assistant = ChatMessage::new(ChatRole::Assistant, "AB");
    assistant.thought = "T".into();
    let part = |thought, end| MessagePart { thought, end };
    assistant.parts = vec![part(false, 1), part(true, 1), part(false, 2)];
    let mut request =
        ChatRequest::new(vec![ChatMessage::new(ChatRole::User, "q"), assistant.clone()]);
    assert!(text_of(&request).ends_with("[INST]q[/INST]A[THINK]T[/THINK]B</s>"));
    // Parts that do not cover the texts are ignored: the thought comes first.
    for parts in [vec![part(false, 1), part(true, 1)], vec![part(false, 2), part(false, 1)]] {
        assistant.parts = parts;
        request.messages[1] = assistant.clone();
        assert!(text_of(&request).ends_with("[INST]q[/INST][THINK]T[/THINK]AB</s>"));
    }
}

/// The GGUF template's and mistral-common's placement: a user turn's single
/// trailing image after text moves first; images stay in place otherwise;
/// tool results keep theirs; other roles refuse them.
#[test]
fn image_placement() {
    let user = |text, offsets: &[usize]| {
        let message = with_images(ChatRole::User, text, offsets);
        let text = text_of(&ChatRequest::new(vec![message]));
        text.split_once("[/MODEL_SETTINGS]").unwrap().1.to_owned()
    };
    assert_eq!(user("look", &[0]), "[INST][IMG]look[/INST]");
    assert_eq!(user("look", &[4]), "[INST][IMG]look[/INST]");
    assert_eq!(user("ab", &[1, 2]), "[INST]a[IMG]b[IMG][/INST]");
    assert_eq!(user("ab", &[1]), "[INST]a[IMG]b[/INST]");
    assert_eq!(user("", &[0]), "[INST][IMG][/INST]");

    // Image k of the request is the k-th in message, then offset, order.
    let request = ChatRequest::new(vec![with_images(ChatRole::User, "ab", &[2, 1])]);
    let rendered = render(&request).unwrap();
    let order: Vec<usize> = rendered
        .items
        .iter()
        .filter_map(|item| if let Item::Image(image) = item { Some(*image) } else { None })
        .collect();
    assert_eq!(order, [0, 1]);
    let sent = &request.messages[0].images;
    let numbered = images(&request);
    assert_eq!(numbered.len(), 2);
    assert!(std::ptr::eq(numbered[0], &sent[1]) && std::ptr::eq(numbered[1], &sent[0]));

    let mut call = ChatMessage::new(ChatRole::Assistant, "");
    call.tool_calls.push(ToolCall {
        id: "abcdefghi".into(),
        name: "f".into(),
        ..ToolCall::default()
    });
    let mut result = with_images(ChatRole::Tool, "r", &[1]);
    result.tool_call_id = "abcdefghi".into();
    let question = ChatMessage::new(ChatRole::User, "q");
    let request = ChatRequest::new(vec![question.clone(), call, result]);
    assert!(
        text_of(&request).ends_with("[TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]r[IMG][/TOOL_RESULTS]")
    );

    for role in [ChatRole::System, ChatRole::Assistant] {
        let request = ChatRequest::new(vec![question.clone(), with_images(role, "x", &[0])]);
        assert_eq!(
            render(&request).unwrap_err(),
            "NemoChonk takes images only in user and tool messages"
        );
    }
}

/// OpenAI's response format and the Responses API's.
#[test]
fn response_formats() {
    let request = |format: &str, responses| ChatRequest {
        response_format_json: format.into(),
        response_format_responses: responses,
        ..ChatRequest::new(vec![ChatMessage::new(ChatRole::User, "x")])
    };
    let settings = |format: &str, responses| {
        let text = render(&request(format, responses)).expect("renders").text();
        let settings = text.split_once("[MODEL_SETTINGS]").unwrap().1;
        settings.split_once("[/MODEL_SETTINGS]").unwrap().0.to_owned()
    };
    assert_eq!(
        settings(
            r#"{"type":"json_schema","json_schema":{"name":"o","schema":{"type":"object"}}}"#,
            false
        ),
        r#"{"json_schema": {"type": "object"}, "reasoning_effort": "high"}"#
    );
    assert_eq!(
        settings(r#"{"type":"json_schema","name":"o","schema":{"type":"array"}}"#, true),
        r#"{"json_schema": {"type": "array"}, "reasoning_effort": "high"}"#
    );
    for responses in [false, true] {
        assert_eq!(
            settings(r#"{"type":"json_object"}"#, responses),
            r#"{"json_schema": {"anyOf": [{"type": "object"}, {"type": "array"}]}, "reasoning_effort": "high"}"#
        );
        // Text without a format.
        for none in [r#"{"type":"text"}"#, "", "[]"] {
            assert_eq!(settings(none, responses), r#"{"reasoning_effort": "high"}"#);
        }
    }
    assert_eq!(
        render(&request(r#"{"type":"json_schema"}"#, true)).unwrap_err(),
        "NemoChonk chat template: response_format json_schema has no schema"
    );
}

// `TestDialect`.

fn scan(text: &str, partial: bool) -> DialectScan {
    scan_tool_calls(text.as_bytes(), partial)
}

fn argument(name: &str, value: &str, is_string: bool) -> gufo_core::text::ScannedArgument {
    gufo_core::text::ScannedArgument { name: name.into(), value: value.into(), is_string }
}

/// One call with `json.dumps`' spacing.
#[test]
fn a_call() {
    let text = format!(
        r#"{CALLS}get_weather{ARGS}{{"city": "Zürich", "days": 3, "opts": {{"x": [1, 2.5, null]}}, "ok": true}}"#
    );
    let scan = scan(&text, false);
    let [call] = &scan.calls[..] else { panic!("{scan:?}") };
    assert!(call.complete && call.valid);
    assert_eq!(call.name, b"get_weather");
    assert_eq!(
        call.arguments,
        [
            argument("city", "Zürich", true),
            argument("days", "3", false),
            argument("opts", r#"{"x": [1, 2.5, null]}"#, false),
            argument("ok", "true", false),
        ]
    );
    assert_eq!(scan.spans, [(0, text.len())]);
}

/// Several calls in a row, a call id, escapes, empty arguments.
#[test]
fn several_calls() {
    let first = format!(r#"{CALLS}a{ARGS}{{"s": "q\"\n\u00e9"}}"#);
    let second = format!("{CALLS}b{CALL_ID}abc123{ARGS}{{}}");
    let third = format!("{CALLS}c{ARGS}\n{{ \"n\" : -1.5e3 }}");
    let scan = scan(&format!("{first}{second}{third}"), false);
    let [a, b, c] = &scan.calls[..] else { panic!("{scan:?}") };
    assert_eq!((&a.name[..], &b.name[..], &c.name[..]), (&b"a"[..], &b"b"[..], &b"c"[..]));
    assert_eq!(a.arguments, [argument("s", "q\"\né", true)]);
    assert!(b.arguments.is_empty() && b.complete);
    assert_eq!(c.arguments, [argument("n", "-1.5e3", false)]);
    let (one, two) = (first.len(), first.len() + second.len());
    assert_eq!(scan.spans, [(0, one), (one, two), (two, two + third.len())]);
}

/// Malformed calls are text; the next marker is still a call.
#[test]
fn malformed_calls() {
    let text =
        format!(r#"{CALLS}x{ARGS}[1, 2]{CALLS}{ARGS}{{}}{CALLS}bad<oops{CALLS}ok{ARGS}{{"k": 1}}"#);
    let scanned = scan(&text, false);
    let [call] = &scanned.calls[..] else { panic!("{scanned:?}") };
    assert_eq!(call.name, b"ok");
    assert_eq!(scanned.spans.len(), 1);
    assert_eq!(scanned.spans[0].1, text.len());
    for object in [
        r#"{"k": tru}"#,
        r#"{"k" 1}"#,
        r#"{"k": 1,}"#,
        r#"{"k": 01}"#,
        r#"{"k": "\x"}"#,
        // A truncated final text has no call.
        r#"{"k": "v"#,
    ] {
        assert!(scan(&format!("{CALLS}f{ARGS}{object}"), false).calls.is_empty(), "{object}");
    }
    let nested = |depth| {
        let (open, close) = ("[".repeat(depth), "]".repeat(depth));
        scan(&format!(r#"{CALLS}f{ARGS}{{"k": {open}{close}}}"#), false).calls.len()
    };
    assert_eq!((nested(100), nested(130)), (1, 0));
}

/// Every prefix of a two-call text scans as a growing view of the final one.
#[test]
fn streamed_calls_grow() {
    let text = format!(
        r#"{CALLS}search{ARGS}{{"q": "naïve \"x\"", "limit": 10, "tags": ["a", "b"]}}{CALLS}ping{ARGS}{{}}"#
    );
    let (mut calls, mut arguments) = (0, 0);
    let mut unfinished = Vec::new();
    for end in 1..=text.len() {
        let scan = scan_tool_calls(&text.as_bytes()[..end], true);
        let count = scan.calls.iter().map(|call| call.arguments.len()).sum();
        assert!(scan.calls.len() >= calls && count >= arguments, "at {end}");
        (calls, arguments) = (scan.calls.len(), count);
        for call in &scan.calls {
            assert!(call.valid && matches!(&call.name[..], b"search" | b"ping"), "at {end}");
        }
        if let Some(open) = scan.calls.last().and_then(|call| call.unfinished.as_ref()) {
            assert_eq!(open.name, b"q");
            assert!(open.value.starts_with(&unfinished), "at {end}");
            unfinished.clone_from(&open.value);
        }
    }
    assert_eq!(unfinished, "naïve \"x\"".as_bytes());
    let last = scan(&text, false);
    assert_eq!((last.calls.len(), last.calls[0].arguments.len()), (2, 3));

    // The name is not complete yet.
    assert!(scan(&format!("{CALLS}sea"), true).calls.is_empty());
    let open = scan(&format!(r#"{CALLS}search{ARGS}{{"q": "hal"#), true);
    assert!(open.spans.is_empty() && open.calls.len() == 1 && !open.calls[0].complete);
    assert_eq!(open.calls[0].unfinished, Some(argument("q", "hal", true)));
    let closed = scan(&format!(r#"{CALLS}search{ARGS}{{"q": "a", "limit": 1"#), true);
    assert_eq!(closed.calls.len(), 1);
    assert_eq!(closed.calls[0].arguments.len(), 1);
    assert_eq!(closed.calls[0].unfinished, None);
}

/// An open string argument holds back an escape that is not complete.
#[test]
fn unfinished_escapes() {
    let open = |value: &str| {
        let scan = scan(&format!(r#"{CALLS}f{ARGS}{{"q": "{value}"#), true);
        String::from_utf8(scan.calls[0].unfinished.clone().unwrap().value).unwrap()
    };
    assert_eq!(open(r"a\"), "a");
    assert_eq!(open(r"a\t\/\b\f\r"), "a\t/\u{8}\u{c}\r");
    assert_eq!(open(r"a\u00e"), "a");
    assert_eq!(open(r"a\u00e9"), "aé");
    // A high surrogate waits for its pair; one without a pair is dropped.
    assert_eq!(open(r"a\ud83d"), "a");
    assert_eq!(open(r"a\ud83d\ude0"), "a");
    assert_eq!(open(r"a\ud83d\ude00b"), "a😀b");
    assert_eq!(open(r"a\ud83d_______"), "a_______");
}

/// What Gufo's dialect registry demands: markers contain `<` and the syntax
/// opens with one of them.
#[test]
fn the_dialect() {
    let dialect: &'static dyn ToolDialect = &NemoChonkDialect;
    assert_eq!(dialect.id(), "nemochonk");
    assert_eq!(dialect.markers(), [CALLS]);
    assert_eq!(dialect.reasoning_markers(), [CALLS]);
    assert!(dialect.closers().is_empty());
    assert!(dialect.markers().iter().all(|marker| marker.contains('<')));
    let syntax = dialect.syntax();
    assert_eq!((syntax.open.as_str(), syntax.name_suffix.as_str()), (CALLS, ARGS));
    assert!(syntax.close.is_empty() && syntax.reasoning_header && syntax.values.any_order_root);
    let text = format!("{CALLS}f{ARGS}{{}}");
    assert_eq!(dialect.scan(text.as_bytes(), &[], false).spans, [(0, text.len())]);

    assert_eq!(stream_spelling("[TOOL_CALLS]"), CALLS);
    assert_eq!(stream_spelling("[ARGS]"), ARGS);
    assert_eq!(stream_spelling("[CALL_ID]"), CALL_ID);
    assert_eq!(stream_spelling("[THINK]"), "[THINK]");
}
