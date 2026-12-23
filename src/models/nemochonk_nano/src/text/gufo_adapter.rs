//! The server's chat request as the chat template's input
//! (`text/nemochonk_gufo_adapter.{hpp,cpp}`).
//!
//! One field of the C++ request is not in gufo-core's: `ToolCall`'s
//! `partial_arguments`, which only C++'s generation parser sets, never a
//! request.

use gufo_core::text::{
    ChatMessage, ChatRequest, ChatRole, ImagePart, ReasoningEffort, ReasoningOptions,
    ToolCall as RequestToolCall, ToolChoice,
};

use super::chat_template::{
    Content, ContentPart, Message, RenderOptions, Rendered, ToolCall, render_chat,
};
use super::json::{self, Value};

/// The request's reasoning controls as the template's `reasoning_effort`,
/// which knows low, high and max (`EffortName`): minimal and low are low,
/// medium and high are high, xhigh and max are max; no effort is the
/// template's default, high. The template cannot turn thinking off, so
/// reasoning disabled renders low, the least thinking the model was trained
/// for, and the model may still think.
pub fn effort_name(reasoning: &ReasoningOptions) -> &'static str {
    if reasoning.enabled == Some(false) {
        return "low";
    }
    match reasoning.effort {
        Some(ReasoningEffort::Minimal | ReasoningEffort::Low) => "low",
        None | Some(ReasoningEffort::Medium | ReasoningEffort::High) => "high",
        Some(ReasoningEffort::XHigh | ReasoningEffort::Max) => "max",
    }
}

/// `s[begin..end]` of a string the request split at byte offsets. The HTTP
/// decoder splits at character boundaries; an offset inside a character
/// (which C++ would cut as bytes) takes the replacement character.
fn slice(s: &str, begin: usize, end: usize) -> String {
    match s.get(begin..end) {
        Some(part) => part.to_owned(),
        None => String::from_utf8_lossy(&s.as_bytes()[begin..end]).into_owned(),
    }
}

/// Whether `m.parts` cover its content and thought in order: ends grow, each
/// kind's last end is its string's size, and a non-empty string has parts
/// (`PartsCover`).
fn parts_cover(m: &ChatMessage) -> bool {
    let covers = |thought: bool, size: usize| {
        let mut ends = m.parts.iter().filter(|part| part.thought == thought).map(|part| part.end);
        ends.clone().is_sorted() && ends.next_back().unwrap_or(0) == size
    };
    covers(false, m.content.len()) && covers(true, m.thought.len())
}

/// An assistant message whose thoughts and text keep the client's order, as
/// the template's `{"type": "thinking"}` parts (`OrderedParts`).
fn ordered_parts(m: &ChatMessage) -> Vec<ContentPart> {
    let mut parts = Vec::new();
    let (mut text, mut thought) = (0, 0);
    for part in &m.parts {
        if part.thought {
            let begin = std::mem::replace(&mut thought, part.end);
            let text = slice(&m.thought, begin, part.end);
            parts.push(ContentPart::Thinking { text, closed: true });
        } else {
            let begin = std::mem::replace(&mut text, part.end);
            parts.push(ContentPart::Text(slice(&m.content, begin, part.end)));
        }
    }
    if !m.framing_suffix.is_empty() {
        if let Some(ContentPart::Text(last)) = parts.last_mut() {
            last.push_str(&m.framing_suffix);
        } else {
            parts.push(ContentPart::Text(m.framing_suffix.clone()));
        }
    }
    parts
}

/// A tool call's arguments as one JSON object (`Arguments`): string
/// arguments as strings, others parsed, or as strings when they do not
/// parse.
fn arguments(call: &RequestToolCall) -> Value {
    let mut object = Value::object();
    for argument in &call.arguments {
        let text = || Value::string(argument.value.as_str());
        let value = if argument.is_string {
            text()
        } else {
            json::parse(argument.value.as_bytes()).unwrap_or_else(|_| text())
        };
        object.set(argument.name.as_str(), value);
    }
    object
}

/// The message's images in content order; those at one offset keep the
/// client's order (`ImageOrder`).
fn images_in_order(m: &ChatMessage) -> Vec<&ImagePart> {
    let mut images: Vec<_> = m.images.iter().collect();
    images.sort_by_key(|image| image.offset);
    images
}

/// A user or tool message's text and images as parts in content order, the
/// images numbered from `next_image` on (`ImageParts`).
fn image_parts(m: &ChatMessage, next_image: &mut usize) -> Vec<ContentPart> {
    let content = format!("{}{}", m.content, m.framing_suffix);
    let mut parts = Vec::new();
    let mut at = 0;
    for image in images_in_order(m) {
        let offset = image.offset.min(m.content.len());
        if offset > at {
            parts.push(ContentPart::Text(slice(&content, at, offset)));
            at = offset;
        }
        parts.push(ContentPart::Image(Some(*next_image)));
        *next_image += 1;
    }
    if at < content.len() {
        parts.push(ContentPart::Text(slice(&content, at, content.len())));
    }
    parts
}

/// The request's messages (`ToMessages`). A user or tool message with images
/// becomes text and image parts in content order; image `k` of the request
/// (message order, then offset order) is part image `k`. Images in system or
/// assistant messages are refused, as mistral-common does.
pub fn to_messages(request: &ChatRequest) -> Result<Vec<Message>, String> {
    let mut next_image = 0;
    request
        .messages
        .iter()
        .map(|m| {
            let assistant = m.role == ChatRole::Assistant;
            let mut reasoning = String::new();
            let content = if !m.images.is_empty() {
                if !matches!(m.role, ChatRole::User | ChatRole::Tool) {
                    return Err("NemoChonk takes images only in user and tool messages".to_owned());
                }
                Content::Parts(image_parts(m, &mut next_image))
            } else if assistant && !m.parts.is_empty() && parts_cover(m) {
                Content::Parts(ordered_parts(m))
            } else {
                if assistant {
                    reasoning.clone_from(&m.thought);
                }
                Content::Text(format!("{}{}", m.content, m.framing_suffix))
            };
            Ok(Message {
                role: m.role.as_str().to_owned(),
                content,
                reasoning,
                tool_call_id: m.tool_call_id.clone(),
                tool_calls: m
                    .tool_calls
                    .iter()
                    .map(|call| ToolCall {
                        id: call.id.clone(),
                        name: call.name.clone(),
                        arguments: arguments(call),
                    })
                    .collect(),
                prefix: false,
            })
        })
        .collect()
}

/// The request's images in the order [`to_messages`] numbers them
/// (`Images`).
pub fn images(request: &ChatRequest) -> Vec<&ImagePart> {
    request.messages.iter().flat_map(images_in_order).collect()
}

/// The declared tools as OpenAI tool objects; none when `tool_choice` is
/// none (`ToTools`).
pub fn to_tools(request: &ChatRequest) -> Vec<Value> {
    if request.tool_choice == ToolChoice::None {
        return Vec::new();
    }
    let tool = |function| {
        Value::Object(vec![
            ("type".to_owned(), Value::string("function")),
            ("function".to_owned(), function),
        ])
    };
    request
        .tools
        .iter()
        .map(|t| {
            // Empty text does not parse.
            if let Ok(definition) = json::parse(t.definition_json.as_bytes()) {
                if definition.find("function").is_some() {
                    return definition;
                }
                // A bare function dictionary.
                if definition.find("name").is_some() {
                    return tool(definition);
                }
            }
            tool(Value::Object(vec![
                ("name".to_owned(), Value::string(t.name.as_str())),
                ("description".to_owned(), Value::string(t.description.as_str())),
                (
                    "parameters".to_owned(),
                    json::parse(t.parameters_json.as_bytes()).unwrap_or_else(|_| Value::object()),
                ),
            ]))
        })
        .collect()
}

/// The template's `response_format` of a request's: the JSON of Chat
/// Completions' `response_format`, or of the Responses API's `text.format`,
/// which holds the schema itself (`{"type": "json_schema", "name": ...,
/// "schema": ..., "strict": ...}`). `None` without a JSON object.
fn response_format(request: &ChatRequest) -> Option<Value> {
    let text = request.response_format_json.as_bytes();
    let format = json::parse(text).ok().filter(Value::is_object)?;
    let is_schema =
        matches!(format.find("type"), Some(Value::String(kind)) if kind == "json_schema");
    if !(request.response_format_responses && is_schema) {
        return Some(format);
    }
    let definition = format.members().iter().filter(|(key, _)| key != "type").cloned().collect();
    Some(Value::Object(vec![
        ("type".to_owned(), Value::string("json_schema")),
        ("json_schema".to_owned(), Value::Object(definition)),
    ]))
}

/// The template options of a request (`ToRenderOptions`).
pub fn to_render_options(request: &ChatRequest) -> RenderOptions {
    RenderOptions {
        reasoning_effort: Some(effort_name(&request.reasoning).to_owned()),
        response_format: response_format(request),
    }
}

/// Renders the request (`Render`); the error is the template's message where
/// it raises, which C++ throws as `std::invalid_argument`.
pub fn render(request: &ChatRequest) -> Result<Rendered, String> {
    render_chat(&to_messages(request)?, &to_tools(request), &to_render_options(request))
        .map_err(|why| format!("NemoChonk chat template: {why}"))
}
