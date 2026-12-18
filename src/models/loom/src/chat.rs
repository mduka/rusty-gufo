//! OpenAI request bodies for a package's chat program, and the canonical
//! tool-call markup Gufo's parsers read (`loom_chat.cpp`).

use gufo_core::json::{self, Value};
use gufo_core::sampling::SamplingConfig;
use gufo_core::text::{
    ChatMessage, ChatRequest, ChatRole, ImageDetail, ReasoningEffort, ToolChoice,
};

/// The role a chat program reads (`RoleName`): developer messages are
/// system messages.
pub fn role_name(role: ChatRole) -> &'static str {
    match role {
        ChatRole::System | ChatRole::Developer => "system",
        ChatRole::User => "user",
        ChatRole::Assistant => "assistant",
        ChatRole::Tool => "tool",
    }
}

/// `text` parsed, else `fallback` (`ParseOr`).
pub fn parse_or(text: &str, fallback: Value) -> Value {
    json::parse_str(text).unwrap_or(fallback)
}

/// Standard base64 with padding (`Base64`).
pub fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (u32::from(chunk[0]) << 16)
            | (u32::from(chunk.get(1).copied().unwrap_or(0)) << 8)
            | u32::from(chunk.get(2).copied().unwrap_or(0));
        let digit = |shift: u32| char::from(ALPHABET[((n >> shift) & 63) as usize]);
        out.push(digit(18));
        out.push(digit(12));
        out.push(if chunk.len() > 1 { digit(6) } else { '=' });
        out.push(if chunk.len() > 2 { digit(0) } else { '=' });
    }
    out
}

/// The media type of encoded image bytes (`MediaType`).
pub fn media_type(bytes: &[u8]) -> &'static str {
    if bytes.len() >= 8 && bytes[0] == 0x89 && bytes[1] == b'P' {
        return "image/png";
    }
    if bytes.len() >= 12 && bytes[0] == b'R' && bytes[8] == b'W' {
        return "image/webp";
    }
    "image/jpeg"
}

/// Text and images in order, as OpenAI content parts with data URLs
/// (`ContentParts`).
pub fn content_parts(message: &ChatMessage) -> Value {
    let mut parts = Value::array();
    let mut at = 0;
    let content = &message.content;
    let mut text = |parts: &mut Value, end: usize| {
        if end > at {
            let part = Value::object()
                .with("type", "text")
                .with("text", content.get(at..end).unwrap_or_default());
            parts.push(part);
        }
        at = end;
    };
    for image in &message.images {
        text(&mut parts, image.offset.min(content.len()));
        let bytes = image.bytes.as_slice();
        let mut url = Value::object()
            .with("url", format!("data:{};base64,{}", media_type(bytes), base64(bytes)));
        if image.detail == ImageDetail::Low {
            url.set("detail", "low");
        }
        parts.push(Value::object().with("type", "image_url").with("image_url", url));
    }
    text(&mut parts, content.len());
    parts
}

fn effort_name(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::Minimal => "minimal",
        ReasoningEffort::Low => "low",
        ReasoningEffort::Medium => "medium",
        ReasoningEffort::High => "high",
        ReasoningEffort::XHigh => "xhigh",
        ReasoningEffort::Max => "max",
    }
}

/// The OpenAI chat body the package's chat program renders (`ChatBody`).
/// Server framing (`framing_suffix`) is not part of it, as in Gufo.
pub fn chat_body(model: &str, request: &ChatRequest, with_effort: bool) -> String {
    let mut body = Value::object().with("model", model);
    let mut messages = Value::array();
    for message in &request.messages {
        let mut out = Value::object().with("role", role_name(message.role));
        out.set(
            "content",
            if message.images.is_empty() {
                Value::from(message.content.as_str())
            } else {
                content_parts(message)
            },
        );
        if message.role == ChatRole::Assistant {
            if !message.thought.is_empty() {
                out.set("reasoning_content", message.thought.as_str());
            }
            if !message.tool_calls.is_empty() {
                let mut calls = Value::array();
                for call in &message.tool_calls {
                    let mut arguments = Value::object();
                    for argument in &call.arguments {
                        arguments.set(
                            &argument.name,
                            if argument.is_string {
                                Value::from(argument.value.as_str())
                            } else {
                                parse_or(&argument.value, Value::from(argument.value.as_str()))
                            },
                        );
                    }
                    let function = Value::object()
                        .with("name", call.name.as_str())
                        .with("arguments", arguments.dump().unwrap_or_default());
                    calls.push(
                        Value::object()
                            .with("id", call.id.as_str())
                            .with("type", "function")
                            .with("function", function),
                    );
                }
                out.set("tool_calls", calls);
            }
        }
        if message.role == ChatRole::Tool && !message.tool_call_id.is_empty() {
            out.set("tool_call_id", message.tool_call_id.as_str());
        }
        messages.push(out);
    }
    body.set("messages", messages);
    // tool_choice "none" renders no tools, as the built-in runners do: the
    // packages' chat programs (checked on hrx-system v0.3.0 packages) render
    // the tools whatever tool_choice says, so the model would still call
    // them.
    if !request.tools.is_empty() && request.tool_choice != ToolChoice::None {
        let mut tools = Value::array();
        for tool in &request.tools {
            let mut definition = parse_or(&tool.definition_json, Value::Null);
            if !definition.is_object() {
                let mut function = Value::object().with("name", tool.name.as_str());
                if !tool.description.is_empty() {
                    function.set("description", tool.description.as_str());
                }
                function.set("parameters", parse_or(&tool.parameters_json, Value::object()));
                definition = Value::object().with("type", "function").with("function", function);
            }
            // "strict" is the host's to enforce (the grammar over the
            // returned logits). Chat programs of hrx-system v0.1.0 packages
            // refused strict=true outright ("strict constrained tool
            // sampling is not implemented"); v0.3.0 ones accept and ignore
            // it. It is sent off so that older packages render too.
            if definition
                .find("function")
                .is_some_and(|function| function.is_object() && function.contains("strict"))
            {
                definition.member_mut("function").set("strict", false);
            }
            tools.push(definition);
        }
        body.set("tools", tools);
        // Required and named tool calls are enforced on the host (the
        // grammar over the returned logits). Chat programs of hrx-system
        // v0.1.0 packages accept only "auto" and "none" for tool_choice, and
        // v0.3.0 ones render every value as "auto", so it is left at the
        // default.
    }
    if let Some(enabled) = request.reasoning.enabled {
        body.set("chat_template_kwargs", Value::object().with("enable_thinking", enabled));
    }
    if with_effort
        && let Some(effort) = request.reasoning.effort
        && request.reasoning.enabled.unwrap_or(true)
    {
        body.set("reasoning_effort", effort_name(effort));
    }
    body.dump().unwrap_or_default()
}

/// A request body that only carries sampling, for row binding
/// (`SamplingBody`); `logits` adds the package's request key that makes the
/// row's selecting spans leave their full logit row.
pub fn sampling_body(model: &str, config: &SamplingConfig, logits: bool) -> String {
    let message = Value::object().with("role", "user").with("content", ".");
    let mut body = Value::object()
        .with("model", model)
        .with("messages", vec![message])
        .with("temperature", f64::from(config.temperature))
        .with("top_p", f64::from(config.top_p));
    if config.top_k > 0 {
        body.set("top_k", config.top_k);
    }
    if config.seed >= 0 {
        body.set("seed", config.seed);
    }
    if logits {
        body.set("logits", true);
    }
    body.dump().unwrap_or_default()
}

/// Tool calls as Gufo's JSON dialect reads them, or with `qwen` its Qwen
/// dialect: string values raw, others as JSON (`ToolMarkup`).
pub fn tool_markup(calls_json: &str, qwen: bool) -> String {
    if calls_json.is_empty() {
        return String::new();
    }
    let calls = match json::parse_str(calls_json) {
        Ok(calls) => calls,
        Err(error) => {
            // Loom writes this JSON itself; a parse failure is a bug, not
            // input.
            eprintln!("loom: dropped unreadable tool calls: {}", error.message());
            return String::new();
        }
    };
    // Qwen's parser also reads a JSON body: used for arguments its tags
    // cannot carry (not an object, a name or key that would end a tag, a
    // value holding the closing delimiter).
    let tag = |text: &str| !text.is_empty() && !text.contains(['<', '>', '\n']);
    let mut markup = String::new();
    for call in calls.items() {
        let Some(function) = call.find("function") else {
            continue;
        };
        let name = function.member_str("name", "");
        let text = function.member_str("arguments", "");
        let arguments = parse_or(&text, Value::from(text.as_str()));
        let spellable = arguments.is_object()
            && tag(&name)
            && arguments.members().iter().all(|(key, value)| {
                tag(key) && !(value.is_string() && value.str().contains("\n</parameter>"))
            });
        if !qwen || !spellable {
            let block = Value::object().with("name", name).with("arguments", arguments);
            markup.push_str("<tool_call>\n");
            markup.push_str(&block.dump().unwrap_or_default());
            markup.push_str("\n</tool_call>");
            continue;
        }
        markup.push_str(&format!("<tool_call>\n<function={name}>\n"));
        for (key, value) in arguments.members() {
            let value = if value.is_string() {
                value.str().to_owned()
            } else {
                value.dump().unwrap_or_default()
            };
            markup.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
        }
        markup.push_str("</function>\n</tool_call>");
    }
    markup
}

#[cfg(test)]
mod tests {
    use super::*;
    use gufo_core::text::{ChatTool, ImagePart, ToolArgument, ToolCall};
    use std::sync::Arc;

    #[test]
    fn base64_pads_like_the_reference() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foob"), "Zm9vYg==");
    }

    #[test]
    fn bodies_carry_messages_tools_and_reasoning() {
        let mut request = ChatRequest::new(vec![
            ChatMessage::new(ChatRole::Developer, "be brief"),
            ChatMessage::new(ChatRole::User, "hi"),
            ChatMessage {
                thought: "think".into(),
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "f".into(),
                    arguments: vec![
                        ToolArgument { name: "a".into(), value: "x".into(), is_string: true },
                        ToolArgument { name: "n".into(), value: "3".into(), is_string: false },
                    ],
                }],
                ..ChatMessage::new(ChatRole::Assistant, "")
            },
            ChatMessage { tool_call_id: "c1".into(), ..ChatMessage::new(ChatRole::Tool, "ok") },
        ]);
        request.tools.push(ChatTool {
            name: "f".into(),
            definition_json:
                r#"{"type":"function","function":{"name":"f","strict":true,"parameters":{}}}"#
                    .into(),
            ..ChatTool::default()
        });
        request.tool_choice = ToolChoice::Required;
        request.reasoning.enabled = Some(true);
        request.reasoning.effort = Some(ReasoningEffort::High);
        assert_eq!(
            chat_body("m", &request, true),
            r#"{"model":"m","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"},{"role":"assistant","content":"","reasoning_content":"think","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"a\":\"x\",\"n\":3}"}}]},{"role":"tool","content":"ok","tool_call_id":"c1"}],"tools":[{"type":"function","function":{"name":"f","strict":false,"parameters":{}}}],"chat_template_kwargs":{"enable_thinking":true},"reasoning_effort":"high"}"#
        );
        assert!(!chat_body("m", &request, false).contains("reasoning_effort"));
        // tool_choice none renders no tools (the package would render them
        // anyway).
        request.tool_choice = ToolChoice::None;
        let none = chat_body("m", &request, true);
        assert!(!none.contains("\"tools\"") && !none.contains("tool_choice"), "{none}");
    }

    #[test]
    fn images_become_data_urls_in_order() {
        let message = ChatMessage {
            images: vec![ImagePart {
                offset: 3,
                bytes: Arc::new(vec![0x89, b'P', b'N', b'G', 0, 0, 0, 0]),
                detail: ImageDetail::Low,
            }],
            ..ChatMessage::new(ChatRole::User, "abcdef")
        };
        assert_eq!(
            content_parts(&message).dump().unwrap(),
            r#"[{"type":"text","text":"abc"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORwAAAAA=","detail":"low"}},{"type":"text","text":"def"}]"#
        );
    }

    #[test]
    fn tool_markup_is_gufo_json() {
        assert_eq!(
            tool_markup(
                r#"[{"id":"x","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}}]"#,
                false
            ),
            "<tool_call>\n{\"name\":\"f\",\"arguments\":{\"a\":1}}\n</tool_call>"
        );
        assert_eq!(tool_markup("", false), "");
    }

    /// A call the package's reader returned at the end, for Qwen's parser
    /// (upstream's `TestRawCalls`).
    #[test]
    fn tool_markup_spells_qwen_where_its_tags_can() {
        let markup = |arguments: &str| {
            let function = Value::object().with("name", "f").with("arguments", arguments);
            let mut calls = Value::array();
            calls.push(Value::object().with("function", function));
            tool_markup(&calls.dump().unwrap(), true)
        };
        assert_eq!(
            markup(r#"{"city":"Paris","n":3}"#),
            "<tool_call>\n<function=f>\n<parameter=city>\nParis\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>"
        );
        // What Qwen's tags cannot carry goes as the JSON body its parser
        // also reads.
        assert_eq!(
            markup(r#""not json""#),
            "<tool_call>\n{\"name\":\"f\",\"arguments\":\"not json\"}\n</tool_call>"
        );
        let delimiter = markup(r#"{"text":"a\n</parameter>\nb"}"#);
        assert!(
            !delimiter.contains("<parameter="),
            "a value holding the closing delimiter: {delimiter}"
        );
        assert!(!markup(r#"{"a>b":1}"#).contains("<parameter="), "a key that would end its tag");
    }

    #[test]
    fn sampling_bodies() {
        let config = SamplingConfig {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 20,
            seed: 5,
            ..SamplingConfig::default()
        };
        assert_eq!(
            sampling_body("m", &config, true),
            r#"{"model":"m","messages":[{"role":"user","content":"."}],"temperature":0.699999988079071,"top_p":0.8999999761581421,"top_k":20,"seed":5,"logits":true}"#
        );
    }
}
