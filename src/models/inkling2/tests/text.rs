//! The checks of `tests/text/text_tests.cpp` that need no tokenizer: the
//! template's text and errors against the jinja2 goldens, the template's
//! behavior beyond them, the JSON helpers, the dialect's literals, gufo-serve's
//! scanner on the renderer's output (its other checks are gufo-serve's) and
//! the pre-tokenizer on invalid UTF-8. The tokenizer's checks are in
//! `text_model.rs` (feature `models`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use common::{Group, load_json, render_cases};
use gufo_inkling2::text::chat_template::{
    Content, Message, Prefix, ReasoningLevel, RenderOptions, Tool, ToolCall, effort_name_for,
    render_chat,
};
use gufo_inkling2::text::json::{self, FloatStyle, float_repr, python_float_repr};
use gufo_inkling2::text::pretokenizer::split_pieces;
use gufo_inkling2::text::tokenizer::incomplete_utf8_tail;
use gufo_inkling2::text::tool_dialect as dialect;
use gufo_serve::tool_dialects::inkling2::{parse_assistant_output, scan_blocks};

fn render(messages: &[Message], tools: &[Tool], options: &RenderOptions) -> String {
    render_chat(messages, tools, options).unwrap_or_else(|e| panic!("render: {e}")).text()
}

fn read_tool() -> Vec<Tool> {
    vec![Tool {
        definition_json: r#"{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}"#.into(),
    }]
}

/// An assistant message holding one call of `read`.
fn read_call() -> Message {
    Message {
        role: "assistant".into(),
        content: Content::None,
        tool_calls: vec![ToolCall {
            id: "c1".into(),
            name: "read".into(),
            arguments_json: r#"{"path":"a"}"#.into(),
        }],
        ..Message::default()
    }
}

#[test]
fn render_goldens_text_and_errors() {
    let goldens = load_json("render_cases.json");
    let (cases, skipped) = render_cases(&goldens);
    let mut text = Group::new("render goldens (text)");
    let mut errs = Group::new("render goldens (errors)");
    for c in &cases {
        let name = c.name;
        let want_err = c.case.find("error").unwrap().as_bool();
        let expected = c.case.find("expected").unwrap().str();
        let result = match &c.messages {
            Some(messages) => render_chat(messages, &c.tools, &c.options),
            None => Err(String::new()),
        };
        if want_err {
            errs.record(result.is_err(), || format!("{name}: expected an error, got a prompt"));
            if let (Err(err), Some(_)) = (&result, &c.messages) {
                errs.record(err == expected, || {
                    format!("{name}: error text '{err}' != '{expected}'")
                });
            }
            continue;
        }
        text.record(result.as_ref().is_ok_and(|r| r.text() == expected), || match &result {
            Ok(r) => format!(
                "{name}: text differs\n  want {}\n  got  {}",
                json::quote_string(expected),
                json::quote_string(&r.text())
            ),
            Err(e) => format!("{name}: render failed: {e}"),
        });
    }
    println!(
        "render cases total {} ({skipped} not applicable to C++)",
        goldens.find("cases").unwrap().items().len()
    );
    text.finish();
    errs.finish();
}

#[test]
fn header_prefix_and_rerender_of_the_generated_call() {
    // The header the model writes first; a turn re-renders the model's own
    // blocks after it, so prompt + generated call equals the template's
    // render of the conversation with that call.
    let tools = read_tool();
    let o = RenderOptions {
        effort_name: Some("none".into()),
        generation_prefix: Prefix::Header,
        ..RenderOptions::default()
    };
    let p = render(&[Message::text("user", "go")], &tools, &o);
    assert!(p.ends_with("<|message_model|>"), "header prefix");
    let again = RenderOptions { generation_prefix: Prefix::None, ..o };
    let full = render(&[Message::text("user", "go"), read_call()], &tools, &again);
    let tail = "read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"path\":\"a\"}}\
                <|end_message|><|content_model_end_sampling|>";
    assert_eq!(full, p + tail, "re-render equals prompt + generated call");

    let o = RenderOptions { generation_prefix: Prefix::HeaderText, ..RenderOptions::default() };
    let t = render(&[Message::text("user", "hi")], &[], &o);
    assert!(t.ends_with("<|message_model|><|content_text|>"), "header+text prefix");
}

#[test]
fn empty_thought_framing() {
    // Reasoning off with tools: the prompt's generation prefix and the
    // re-render of the assistant message the model then writes are the same
    // tokens.
    let tools = read_tool();
    let o = RenderOptions {
        effort_name: Some("none".into()),
        empty_thought_for_assistants: true,
        generation_prefix: Prefix::EmptyThought,
        ..RenderOptions::default()
    };
    let p = render(&[Message::text("user", "go")], &tools, &o);
    let again = RenderOptions { generation_prefix: Prefix::None, ..o };
    let full = render(&[Message::text("user", "go"), read_call()], &tools, &again);
    assert!(
        p.ends_with("<|message_model|><|content_thinking|><|end_message|>"),
        "empty thought prefix"
    );
    let tail = "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":\
                {\"path\":\"a\"}}<|end_message|><|content_model_end_sampling|>";
    assert_eq!(full, p + tail, "re-render equals prompt + generated call");
    // The template itself (flag off) has no empty thought.
    let plain = RenderOptions { effort_name: Some("none".into()), ..RenderOptions::default() };
    let t = render(&[Message::text("user", "go"), read_call()], &tools, &plain);
    assert!(!t.contains("<|content_thinking|>"), "template has no empty thought");
}

#[test]
fn reasoning_controls() {
    assert_eq!(effort_name_for(Some(false), Some(ReasoningLevel::High)).as_deref(), Some("none"));
    assert_eq!(effort_name_for(None, None), None, "unspecified: template default");
    assert_eq!(effort_name_for(Some(true), None), None, "enabled only: template default");
    assert_eq!(effort_name_for(Some(true), Some(ReasoningLevel::XHigh)).as_deref(), Some("xhigh"));
    assert_eq!(effort_name_for(None, Some(ReasoningLevel::Minimal)).as_deref(), Some("minimal"));
    let text_for = |name: Option<&str>| {
        let o = RenderOptions { effort_name: name.map(Into::into), ..RenderOptions::default() };
        render(&[Message::text("user", "x")], &[], &o)[..100].to_owned()
    };
    assert_eq!(text_for(None), text_for(Some("high")), "default equals high");
    assert!(text_for(Some("none")).contains("level: 0<|end"), "none prints 0");
}

#[test]
fn effort_quantized_as_tml_renderers() {
    // Milli-effort, then hundredths, halves to even.
    let level = |e: f64| {
        let o = RenderOptions { effort_number: Some(e), ..RenderOptions::default() };
        let t = render(&[Message::text("user", "x")], &[], &o);
        let at = t.find("level: ").unwrap() + 7;
        t[at..at + t[at..].find('<').unwrap()].to_owned()
    };
    for (e, want) in [
        (0.125, "0.12"),
        (0.135, "0.14"),
        (0.555, "0.56"),
        (0.0015, "0"),
        (0.7, "0.7"),
        (0.99, "0.99"),
        // Not in C++: a tie at the milli stage (134.5 -> 134, not 135).
        (0.1345, "0.13"),
    ] {
        assert_eq!(level(e), want, "effort {e}");
    }
}

#[test]
fn number_spellings() {
    // tml-renderers: declarations keep the exponent sign, call arguments
    // drop it.
    let cases = [
        (1e20, FloatStyle::Tml, "1e+20"),
        (1e20, FloatStyle::TmlUnsigned, "1e20"),
        (1e15, FloatStyle::TmlUnsigned, "1000000000000000.0"),
        (1e-5, FloatStyle::TmlUnsigned, "0.00001"),
        (2.5e-5, FloatStyle::Tml, "0.000025"),
        (1.5e-7, FloatStyle::Tml, "1.5e-7"),
        (5e-324, FloatStyle::Tml, "5e-324"),
        (-2.5e300, FloatStyle::Tml, "-2.5e+300"),
        (-0.0, FloatStyle::Tml, "-0.0"),
    ];
    for (d, style, want) in cases {
        assert_eq!(float_repr(d, style), want, "tml float spelling of {d:e}");
    }
    assert_eq!(python_float_repr(1e-5), "1e-05", "python spelling unchanged");
    assert_eq!(python_float_repr(1e20), "1e+20", "python spelling unchanged");
    // Python repr.
    let python = [
        (0.1, "0.1"),
        (1e-05, "1e-05"),
        (1e16, "1e+16"),
        (123456789012345680.0, "1.2345678901234568e+17"),
        (100.0, "100.0"),
        (0.0001, "0.0001"),
        (0.00001, "1e-05"),
        (1e15, "1000000000000000.0"),
        (-2.5, "-2.5"),
    ];
    for (d, want) in python {
        assert_eq!(python_float_repr(d), want, "python float repr of {d:e}");
    }
}

#[test]
fn preserve_thinking_false_drops_old_thoughts_only() {
    let mut m = vec![
        Message::text("user", "q1"),
        Message::text("assistant", "a1"),
        Message::text("user", "q2"),
        Message::text("assistant", "a2"),
    ];
    m[1].reasoning_content = "old".into();
    m[3].reasoning_content = "new".into();
    let keep = RenderOptions::default();
    let drop = RenderOptions { preserve_thinking: Some(false), ..RenderOptions::default() };
    let (a, b) = (render(&m, &[], &keep), render(&m, &[], &drop));
    assert!(a.contains("old") && a.contains("new"), "kept");
    assert!(!b.contains("old") && b.contains("new"), "dropped old only");
    let mut m2 = m.clone();
    m2[1].reasoning_content.clear();
    let c = render(&m2, &[], &keep);
    assert!(!c.contains("<|content_thinking|>old"), "sanity");
    assert_eq!(b, c, "drop equals removing the thought");
}

#[test]
fn renderer_output_reads_back() {
    // Everything the renderer writes for an assistant turn is read back by
    // the scanner.
    let mut m = Message::text("assistant", "");
    m.reasoning_content = "think".into();
    m.tool_calls = vec![
        ToolCall {
            id: "1".into(),
            name: "get_weather".into(),
            arguments_json: r#"{"unit":"c","city":"Par\"is","n":[1,2.50],"o":{"b":1,"a":null}}"#
                .into(),
        },
        ToolCall { id: "2".into(), name: "noargs".into(), arguments_json: "{}".into() },
    ];
    let all = render(&[Message::text("user", "hi"), m], &[], &RenderOptions::default());
    let turn = &all.as_bytes()[all.find("<|message_model|>").unwrap()..];
    let parsed = parse_assistant_output(turn);
    assert_eq!(parsed.reasoning, b"think");
    let names: Vec<&[u8]> = parsed.tool_calls.iter().map(|c| c.name.as_slice()).collect();
    assert_eq!(names, [&b"get_weather"[..], b"noargs"]);
    assert_eq!(
        String::from_utf8_lossy(&parsed.tool_calls[0].arguments_json),
        r#"{"city":"Par\"is","n":[1,2.5],"o":{"b":1,"a":null},"unit":"c"}"#
    );
    assert_eq!(parsed.tool_calls[1].arguments_json, b"{}", "empty args");
    let scan = scan_blocks(turn, false);
    assert!(scan.calls.len() == 2 && scan.spans.len() == 2, "scan");
    assert!(scan.calls[0].valid && scan.calls[0].complete, "scan");
    let args = &scan.calls[0].arguments;
    assert_eq!(args.len(), 4);
    assert!(args[0].name == b"city" && args[0].value == b"Par\"is" && args[0].is_string);
    assert!(args[1].name == b"n" && args[1].value == b"[1,2.5]" && !args[1].is_string);
}

#[test]
fn dialect_literals() {
    assert_eq!(dialect::REASONING_OPEN, format!("{}{}", dialect::HEADER, dialect::THINKING));
    assert_eq!(
        dialect::REASONING_CLOSE,
        format!("{}{}{}", dialect::END_MESSAGE, dialect::HEADER, dialect::CONTENT_TEXT)
    );
}

#[test]
fn incomplete_utf8_tails() {
    assert_eq!(incomplete_utf8_tail(b"abc"), 0, "tail none");
    assert_eq!(incomplete_utf8_tail(b"a\xE4\xB8"), 2, "tail 2");
    assert_eq!(incomplete_utf8_tail(b"a\xE4\xB8\xAD"), 0, "tail complete");
    assert_eq!(incomplete_utf8_tail(b"\xFF"), 0, "tail invalid lead");
}

#[test]
fn pieces_tile_invalid_utf8() {
    let bad = b"ab\xFF\xFEc\xC3 d\xE4\xB8 e\xF0\x9F\x98 \n";
    let mut pieces = Vec::new();
    split_pieces(bad, &mut pieces);
    let mut pos = 0;
    for &(b, e) in &pieces {
        assert!(b == pos && e > b, "tiling on invalid UTF-8: {pieces:?}");
        pos = e;
    }
    assert_eq!(pos as usize, bad.len(), "tiling on invalid UTF-8");
}
