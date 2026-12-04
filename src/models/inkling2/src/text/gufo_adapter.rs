//! The pure part of the glue between Gufo's text API and the text front-end
//! (`text/gufo_adapter.hpp`): a chat request as the template's messages,
//! tools and options, the prompt's generation framing, and the reasoning
//! and stop tokens. Gufo's `ext::ChatRequest` is gufo-core's
//! [`ChatRequest`] here. What the runner computes per token (held header
//! text, the streamed tool dialect, grammar markers) waits for the serving
//! integration; its literals are below.

use gufo_core::text::{
    ChatMessage, ChatRequest, ReasoningEffort, ReasoningTags, ToolCall as RequestToolCall,
    ToolChoice,
};

use super::chat_template::{
    self, Content, ContentPart, Message, PartKind, Prefix, PromptTokens, ReasoningLevel,
    RenderOptions, Tool, ToolCall,
};
use super::json::{self, DumpOptions, Value};
use super::tokenizer::Tokenizer;
use super::tool_dialect as dialect;

/// The reasoning budget's tags (`BudgetTags`): `<|content_thinking|>` opens
/// it, `<|end_message|>` is forced at the end and closes it early.
pub fn budget_tags() -> ReasoningTags {
    ReasoningTags {
        start: dialect::BUDGET_START,
        forced_end: dialect::BUDGET_FORCED_END,
        ends: &[dialect::BUDGET_FORCED_END],
    }
}

/// The reasoning delimiters of the streamed text (runner.cpp,
/// `ReasoningDelimiters`): the open framing, and one `<|end_message|>`
/// closing the block. A turn may think again after an answer block, so the
/// opener repeats (C++ `repeats = true`).
pub const REASONING_DELIMITERS: (&str, &str) = (dialect::REASONING_OPEN, dialect::END_MESSAGE);

/// The reasoning markers grammars see (runner.cpp,
/// `ReasoningGrammarMarkers`): the prompt already wrote the thought's
/// header, so the model opens it with `<|content_thinking|>` alone and
/// closes it with the answer block's framing.
pub const REASONING_GRAMMAR_MARKERS: (&str, &str) = (dialect::THINKING, dialect::REASONING_CLOSE);

/// A tool call's arguments as one JSON object text, in `json.dumps`'
/// spelling (`ArgumentsJson`): string arguments as strings, others parsed,
/// or as strings when they do not parse.
pub fn arguments_json(call: &RequestToolCall) -> String {
    let mut obj = Value::object();
    for a in &call.arguments {
        let value = if a.is_string {
            Value::string(a.value.as_str())
        } else {
            json::parse(a.value.as_bytes()).unwrap_or_else(|_| Value::string(a.value.as_str()))
        };
        obj.set(a.name.as_str(), value);
    }
    json::dump(&obj, &DumpOptions::default())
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
pub fn parts_cover(m: &ChatMessage) -> bool {
    let (mut text, mut thought) = (0, 0);
    let (mut any_text, mut any_thought) = (false, false);
    for part in &m.parts {
        let (at, size) = if part.thought {
            (&mut thought, m.thought.len())
        } else {
            (&mut text, m.content.len())
        };
        if part.end < *at || part.end > size {
            return false;
        }
        *at = part.end;
        if part.thought {
            any_thought = true;
        } else {
            any_text = true;
        }
    }
    text == m.content.len()
        && thought == m.thought.len()
        && (any_text || m.content.is_empty())
        && (any_thought || m.thought.is_empty())
}

/// The parts of a message in their order: thoughts and text in place, and
/// images at their content offsets (`OrderedParts`).
fn ordered_parts(m: &ChatMessage) -> Vec<ContentPart> {
    let mut parts = Vec::new();
    let (mut text, mut thought, mut image) = (0, 0, 0);
    let mut images_to = |parts: &mut Vec<ContentPart>, offset: usize| {
        while image < m.images.len() && m.images[image].offset <= offset {
            parts.push(ContentPart::new(PartKind::Image, ""));
            image += 1;
        }
    };
    for part in &m.parts {
        if part.thought {
            parts.push(ContentPart::new(PartKind::Thinking, slice(&m.thought, thought, part.end)));
            thought = part.end;
            continue;
        }
        images_to(&mut parts, text);
        parts.push(ContentPart::new(PartKind::Text, slice(&m.content, text, part.end)));
        text = part.end;
    }
    images_to(&mut parts, m.content.len());
    if !m.framing_suffix.is_empty() {
        match parts.last_mut() {
            Some(last) if last.kind == PartKind::Text => last.text.push_str(&m.framing_suffix),
            _ => parts.push(ContentPart::new(PartKind::Text, m.framing_suffix.as_str())),
        }
    }
    parts
}

/// The template's messages of a request (`ToMessages`).
pub fn to_messages(request: &ChatRequest) -> Vec<Message> {
    request
        .messages
        .iter()
        .map(|m| {
            let text = format!("{}{}", m.content, m.framing_suffix);
            let ordered = !m.parts.is_empty() && parts_cover(m);
            let content = if ordered {
                Content::Parts(ordered_parts(m))
            } else if m.images.is_empty() {
                Content::Text(text)
            } else {
                // Images sit at byte offsets of the content: text before,
                // the image, text after.
                let mut parts = Vec::new();
                let mut cursor = 0;
                for image in &m.images {
                    let at = image.offset.min(m.content.len());
                    if at > cursor {
                        parts.push(ContentPart::new(PartKind::Text, slice(&text, cursor, at)));
                    }
                    parts.push(ContentPart::new(PartKind::Image, ""));
                    cursor = cursor.max(at);
                }
                if cursor < text.len() {
                    parts.push(ContentPart::new(PartKind::Text, slice(&text, cursor, text.len())));
                }
                Content::Parts(parts)
            };
            Message {
                role: m.role.as_str().into(),
                content,
                name: m.name.clone(),
                // Ordered parts carry the thoughts in their place.
                reasoning_content: if ordered { String::new() } else { m.thought.clone() },
                tool_call_id: m.tool_call_id.clone(),
                tool_calls: m
                    .tool_calls
                    .iter()
                    .map(|c| ToolCall {
                        id: c.id.clone(),
                        name: c.name.clone(),
                        arguments_json: arguments_json(c),
                    })
                    .collect(),
            }
        })
        .collect()
}

/// The template's tools of a request; none when `tool_choice` is none
/// (`ToTools`).
pub fn to_tools(request: &ChatRequest) -> Vec<Tool> {
    if request.tool_choice == ToolChoice::None {
        return Vec::new();
    }
    request
        .tools
        .iter()
        .map(|t| {
            if !t.definition_json.is_empty() {
                return Tool { definition_json: t.definition_json.clone() };
            }
            let mut function = Value::object();
            function.set("name", Value::string(t.name.as_str()));
            function.set("description", Value::string(t.description.as_str()));
            function.set(
                "parameters",
                json::parse(t.parameters_json.as_bytes()).unwrap_or_else(|_| Value::object()),
            );
            let mut tool = Value::object();
            tool.set("type", Value::string("function"));
            tool.set("function", function);
            Tool { definition_json: json::dump(&tool, &DumpOptions::default()) }
        })
        .collect()
}

/// `LevelOf`.
pub fn level_of(effort: Option<ReasoningEffort>) -> Option<ReasoningLevel> {
    Some(match effort? {
        ReasoningEffort::Minimal => ReasoningLevel::Minimal,
        ReasoningEffort::Low => ReasoningLevel::Low,
        ReasoningEffort::Medium => ReasoningLevel::Medium,
        ReasoningEffort::High => ReasoningLevel::High,
        ReasoningEffort::XHigh => ReasoningLevel::XHigh,
        ReasoningEffort::Max => ReasoningLevel::Max,
    })
}

/// Tools are in play and the request insists on a call (`CallRequired`).
pub fn call_required(request: &ChatRequest) -> bool {
    !request.tools.is_empty() && request.tool_choice == ToolChoice::Required
}

/// The template options of a request (`ToRenderOptions`).
///
/// Gufo's "reasoning off" (enabled false, effort none) renders the
/// template's level 0, which does not stop the model from thinking (the
/// model card: the minimum "does not fully disable reasoning"; it opens a
/// thinking block at level 0 as at every other level). As in llama.cpp, the
/// model then decides: the prompt ends with the assistant header it writes
/// first anyway (log-probability ~0), so its first generated token is the
/// thinking opener, the answer's or a call's, and a reasoning budget starts
/// counting at the opener.
pub fn to_render_options(request: &ChatRequest) -> RenderOptions {
    let reasoning = &request.reasoning;
    RenderOptions {
        effort_name: chat_template::effort_name_for(reasoning.enabled, level_of(reasoning.effort)),
        preserve_thinking: reasoning.preserve_thinking,
        generation_prefix: Prefix::Header,
        ..RenderOptions::default()
    }
}

/// The tokens at the end of the prompt that open the assistant's reply,
/// the cache's mutable assistant framing (`GenerationFramingTokens`): the
/// next turn re-renders them as part of the assistant message, so a
/// checkpoint is reusable only up to just before them. The template itself
/// has no generation prompt (zero).
pub fn generation_framing_tokens(request: &ChatRequest) -> usize {
    to_render_options(request).generation_prefix.tokens()
}

/// The template's text of a request, control tokens spelled out
/// (runner.cpp, `RenderPrompt`).
pub fn render_prompt(request: &ChatRequest) -> Result<String, String> {
    let r = chat_template::render_chat(
        &to_messages(request),
        &to_tools(request),
        &to_render_options(request),
    )?;
    Ok(r.text())
}

/// The prompt tokens of a request, with `image_counts` placeholders per
/// image when given (`RenderAndTokenize`). The error is the template's
/// message, which C++ throws as `std::invalid_argument`.
pub fn render_and_tokenize(
    tokenizer: &Tokenizer,
    request: &ChatRequest,
    image_counts: Option<&[usize]>,
) -> Result<PromptTokens, String> {
    let mut options = to_render_options(request);
    if let Some(counts) = image_counts {
        options.image_counts = counts.to_vec();
    }
    chat_template::render_and_tokenize(
        tokenizer,
        &to_messages(request),
        &to_tools(request),
        &options,
    )
}

#[cfg(test)]
mod tests {
    use gufo_core::text::{
        ChatRole, ChatTool, ImagePart, MessagePart, ReasoningOptions, ToolArgument,
    };

    use super::*;

    #[test]
    fn requests_map_onto_the_template() {
        let mut call = RequestToolCall { id: "c1".into(), name: "f".into(), ..Default::default() };
        call.arguments = vec![
            ToolArgument { name: "s".into(), value: "x".into(), is_string: true },
            ToolArgument { name: "n".into(), value: "1.50".into(), is_string: false },
            ToolArgument { name: "bad".into(), value: "{".into(), is_string: false },
        ];
        assert_eq!(arguments_json(&call), r#"{"s": "x", "n": 1.5, "bad": "{"}"#);

        let mut assistant = ChatMessage::new(ChatRole::Assistant, "ab");
        assistant.thought = "t".into();
        assistant.parts = vec![
            MessagePart { thought: false, end: 1 },
            MessagePart { thought: true, end: 1 },
            MessagePart { thought: false, end: 2 },
        ];
        let mut user = ChatMessage::new(ChatRole::User, "hi");
        let image = ImagePart { offset: 1, bytes: Default::default(), detail: Default::default() };
        user.images = vec![image];
        let mut request =
            ChatRequest::new(vec![ChatMessage::new(ChatRole::Developer, "d"), user, assistant]);
        request.tools =
            vec![ChatTool { name: "f".into(), description: "g".into(), ..Default::default() }];
        let messages = to_messages(&request);
        assert_eq!(messages[0].role, "system");
        assert_eq!(
            messages[1].content,
            Content::Parts(vec![
                ContentPart::new(PartKind::Text, "h"),
                ContentPart::new(PartKind::Image, ""),
                ContentPart::new(PartKind::Text, "i"),
            ])
        );
        assert_eq!(
            messages[2].content,
            Content::Parts(vec![
                ContentPart::new(PartKind::Text, "a"),
                ContentPart::new(PartKind::Thinking, "t"),
                ContentPart::new(PartKind::Text, "b"),
            ])
        );
        assert!(messages[2].reasoning_content.is_empty());
        assert_eq!(
            to_tools(&request)[0].definition_json,
            r#"{"type": "function", "function": {"name": "f", "description": "g", "parameters": {}}}"#
        );
        assert!(!call_required(&request));
        request.tool_choice = ToolChoice::None;
        assert!(to_tools(&request).is_empty());

        request.reasoning =
            ReasoningOptions { enabled: Some(false), ..ReasoningOptions::default() };
        let options = to_render_options(&request);
        assert_eq!(options.effort_name.as_deref(), Some("none"));
        assert_eq!(options.generation_prefix, Prefix::Header);
        assert_eq!(generation_framing_tokens(&request), 1);
        let prompt = render_prompt(&request).expect("renders");
        assert!(prompt.starts_with(
            "<|message_system|><|content_text|>d<|end_message|><|message_system|>\
             <|content_text|>Thinking effort level: 0<|end_message|>"
        ));
        assert!(prompt.ends_with("<|content_model_end_sampling|><|message_model|>"));
    }
}
