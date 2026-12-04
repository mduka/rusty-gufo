//! The renderer of the official `chat_template.jinja` (Inkling 2 Mini), byte
//! for byte and without a Jinja engine (`text/chat_template.hpp`,
//! `text/chat_template.cpp`); checked against the jinja2/transformers
//! goldens (`tests/fixtures/render_cases.json`).
//!
//! The template has no generation prompt: the prompt ends after the last
//! message and the model writes `<|message_model|>` itself.
//! [`RenderOptions::generation_prefix`] can append the header (and
//! optionally the text-content token) to the prompt.

use super::json::{self, DumpOptions, FloatStyle, Value};
use super::tokenizer::{TokenId, Tokenizer};

const MSG_USER: &str = "<|message_user|>";
const MSG_MODEL: &str = "<|message_model|>";
const MSG_SYSTEM: &str = "<|message_system|>";
const MSG_TOOL: &str = "<|message_tool|>";
const TEXT: &str = "<|content_text|>";
const THINKING: &str = "<|content_thinking|>";
const IMAGE: &str = "<|content_image|>";
const IMAGE_PLACEHOLDER: &str = "<|unused_200054|>";
const INVOKE_JSON: &str = "<|content_invoke_tool_json|>";
const XML: &str = "<|content_xml|>";
const END: &str = "<|end_message|>";
const END_SAMPLING: &str = "<|content_model_end_sampling|>";

/// `ToolCall`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// A JSON object; empty means `{}`.
    pub arguments_json: String,
}

/// `ContentPart::Kind`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PartKind {
    #[default]
    Text,
    Image,
    Audio,
    /// An assistant thought in its place among the text parts, as the
    /// reference renderer reads `{"type": "thinking", "thinking": ...}`.
    Thinking,
}

/// `ContentPart`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ContentPart {
    pub kind: PartKind,
    pub text: String,
}

impl ContentPart {
    pub fn new(kind: PartKind, text: impl Into<String>) -> Self {
        Self { kind, text: text.into() }
    }
}

/// A message's content (`Message::content_kind` with `content` and
/// `parts`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Content {
    /// `None` in the request.
    None,
    Text(String),
    Parts(Vec<ContentPart>),
}

impl Default for Content {
    fn default() -> Self {
        Self::Text(String::new())
    }
}

/// `Message`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Message {
    /// system | user | assistant | tool.
    pub role: String,
    pub content: Content,
    pub name: String,
    pub reasoning_content: String,
    pub tool_call_id: String,
    pub tool_calls: Vec<ToolCall>,
}

impl Message {
    /// A message with text content (`Message::Text`).
    pub fn text(role: impl Into<String>, text: impl Into<String>) -> Self {
        Self { role: role.into(), content: Content::Text(text.into()), ..Self::default() }
    }

    fn parts(&self) -> &[ContentPart] {
        match &self.content {
            Content::Parts(parts) => parts,
            _ => &[],
        }
    }
}

/// One OpenAI-style tool object (`{"type":"function","function":{...}}`) or
/// a bare function dictionary, as JSON text (`Tool`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Tool {
    pub definition_json: String,
}

/// Provider-neutral effort levels (Gufo's `ReasoningEffort`) and the
/// template's names (`ReasoningLevel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningLevel {
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

/// What follows the template output so that generation continues inside an
/// assistant block (`RenderOptions::Prefix`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Prefix {
    /// Exactly the template.
    #[default]
    None,
    Header,
    HeaderText,
    /// A finished empty thinking block (header, thinking token, end): the
    /// answer or a call follows.
    EmptyThought,
}

impl Prefix {
    /// The control tokens this prefix appends.
    pub fn tokens(self) -> usize {
        match self {
            Self::None => 0,
            Self::Header => 1,
            Self::HeaderText => 2,
            Self::EmptyThought => 3,
        }
    }
}

/// `RenderOptions`.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderOptions {
    /// Template name: none, minimal, low, medium, high, xhigh, max. Unset and
    /// no numeric effort: the template default (0.9, as "high").
    pub effort_name: Option<String>,
    /// Numeric effort in [0, 0.99]; used when `effort_name` is unset.
    pub effort_number: Option<f64>,
    /// Unset or true: `reasoning_content` is rendered for every assistant
    /// message, as the template does. False: dropped for assistant messages
    /// before the last user message (a Gufo-level option; the template has
    /// no such rule).
    pub preserve_thinking: Option<bool>,
    /// Placeholder tokens written per image (the template writes one).
    pub image_placeholders: usize,
    /// Per-image placeholder counts in the order the images appear: image
    /// `k` takes `image_counts[k]` when present, else
    /// `image_placeholders`. The runner sets one per image (its token
    /// count).
    pub image_counts: Vec<usize>,
    /// Not the template: an assistant message without a (shown) thought is
    /// rendered with a finished empty thinking block before its content and
    /// calls. It is the framing a request with
    /// `generation_prefix == Prefix::EmptyThought` puts in the prompt, so
    /// what the model then writes and the next turn's re-render of that
    /// message are the same tokens.
    pub empty_thought_for_assistants: bool,
    /// What to append after the template output. `Prefix::None` is exactly
    /// the template.
    pub generation_prefix: Prefix,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            effort_name: None,
            effort_number: None,
            preserve_thinking: None,
            image_placeholders: 1,
            image_counts: Vec::new(),
            empty_thought_for_assistants: false,
            generation_prefix: Prefix::None,
        }
    }
}

/// Maps Gufo's reasoning controls onto the template: `enabled == false` is
/// "none", an effort maps to its namesake, enabled or unset without an
/// effort leaves the template default (`EffortNameFor`).
pub fn effort_name_for(enabled: Option<bool>, level: Option<ReasoningLevel>) -> Option<String> {
    if enabled == Some(false) {
        return Some("none".into());
    }
    let name = match level? {
        ReasoningLevel::Minimal => "minimal",
        ReasoningLevel::Low => "low",
        ReasoningLevel::Medium => "medium",
        ReasoningLevel::High => "high",
        ReasoningLevel::XHigh => "xhigh",
        ReasoningLevel::Max => "max",
    };
    Some(name.into())
}

/// One item of a rendered prompt (`Rendered::Item`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Item {
    /// A control-token spelling.
    Control(&'static str),
    /// User data or framing between control tokens: never parsed for
    /// special tokens, so a client cannot inject `<|end_message|>`.
    Text(String),
}

impl Item {
    pub fn text(&self) -> &str {
        match self {
            Self::Control(s) => s,
            Self::Text(s) => s,
        }
    }

    pub fn is_control(&self) -> bool {
        matches!(self, Self::Control(_))
    }
}

/// The prompt as a sequence of control-token literals and plain-text spans
/// (`Rendered`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Rendered {
    pub items: Vec<Item>,
    /// The indices of the items that are the image placeholder token.
    pub image_items: Vec<usize>,
}

impl Rendered {
    /// The concatenation, equal to the jinja2 output (`Text`).
    pub fn text(&self) -> String {
        let mut s = String::with_capacity(self.items.iter().map(|i| i.text().len()).sum());
        for item in &self.items {
            s.push_str(item.text());
        }
        s
    }

    fn control(&mut self, s: &'static str) {
        self.items.push(Item::Control(s));
    }

    fn plain(&mut self, s: impl Into<String>) {
        self.items.push(Item::Text(s.into()));
    }

    fn placeholder(&mut self) {
        self.image_items.push(self.items.len());
        self.control(IMAGE_PLACEHOLDER);
    }
}

fn role_token(role: &str) -> Option<&'static str> {
    match role {
        "user" => Some(MSG_USER),
        "assistant" => Some(MSG_MODEL),
        "system" => Some(MSG_SYSTEM),
        "tool" => Some(MSG_TOOL),
        _ => None,
    }
}

/// The effort as a number (`EffortValue`): a name after trimming C
/// white space, else the number, else the default 0.9.
fn effort_value(o: &RenderOptions) -> Result<f64, String> {
    if let Some(name) = &o.effort_name {
        let key = name.trim_matches(|c| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0c' | '\x0b'));
        const LEVELS: [(&str, f64); 7] = [
            ("none", 0.0),
            ("minimal", 0.1),
            ("low", 0.2),
            ("medium", 0.7),
            ("high", 0.9),
            ("xhigh", 0.99),
            ("max", 0.99),
        ];
        return LEVELS
            .iter()
            .find(|(k, _)| *k == key)
            .map(|&(_, v)| v)
            .ok_or_else(|| format!("Unknown reasoning_effort: {name}"));
    }
    let num = o.effort_number.unwrap_or(0.9);
    if !(0.0..=0.99).contains(&num) {
        return Err("reasoning_effort must be in [0.0, 0.99]".into());
    }
    Ok(num)
}

/// The reference renderer (tml-renderers) quantizes the effort to integer
/// milli-effort, then to hundredths, rounding halves to even both times, and
/// writes the shortest decimal: 0.125 -> "0.12", 0.0015 -> "0". The named
/// levels are unchanged (`EffortText`).
fn effort_text(num: f64) -> String {
    let milli = (num * 1000.0).round_ties_even();
    let hundredths = (milli / 1000.0 * 100.0).round_ties_even() / 100.0;
    if hundredths == 0.0 {
        return "0".into();
    }
    if hundredths == 1.0 {
        return "1".into();
    }
    json::python_float_repr(hundredths)
}

fn emit_effort(r: &mut Rendered, num: f64) {
    r.control(MSG_SYSTEM);
    r.control(TEXT);
    r.plain(format!("Thinking effort level: {}", effort_text(num)));
    r.control(END);
}

/// The tool declarations as the template lists them (`BuildToolSpecs`).
fn build_tool_specs(tools: &[Tool]) -> Result<Value, String> {
    let mut specs = Vec::with_capacity(tools.len());
    for t in tools {
        let tool = match json::parse(t.definition_json.as_bytes()) {
            Ok(tool) if tool.is_object() => tool,
            Ok(_) => return Err("tool definition is not a JSON object: ".into()),
            Err(e) => return Err(format!("tool definition is not a JSON object: {e}")),
        };
        let function = tool.find("function").unwrap_or(&tool);
        if !function.is_object() {
            return Err("tool function must be an object".into());
        }
        let Some(name) = function.find("name") else {
            return Err("tool function has no name".into());
        };
        let truthy = |key: &str| function.find(key).filter(|v| v.truthy()).cloned();
        let mut spec = Value::object();
        spec.set("description", truthy("description").unwrap_or_else(|| Value::string("")));
        spec.set("name", name.clone());
        spec.set("parameters", truthy("parameters").unwrap_or_else(Value::object));
        spec.set(
            "type",
            tool.find("type")
                .filter(|v| v.truthy())
                .cloned()
                .unwrap_or_else(|| Value::string("function")),
        );
        specs.push(spec);
    }
    Ok(Value::Array(specs))
}

/// Renders a chat; the error is the template's message where it would
/// raise (`RenderChat`).
pub fn render_chat(
    messages: &[Message],
    tools: &[Tool],
    options: &RenderOptions,
) -> Result<Rendered, String> {
    let mut b = Rendered::default();
    let effort = effort_value(options)?;

    if !tools.is_empty() {
        let specs = build_tool_specs(tools)?;
        b.control(MSG_SYSTEM);
        b.plain("tool_declare");
        b.control(XML);
        let declared = DumpOptions {
            sort_keys: true,
            item_separator: ",",
            key_separator: ":",
            floats: FloatStyle::Tml,
        };
        b.plain(json::dump(&specs, &declared));
        b.control(END);
    }

    let last_user = messages.iter().rposition(|m| m.role == "user").unwrap_or(messages.len());
    let drop_old_thinking = options.preserve_thinking == Some(false);

    let mut effort_emitted = false;
    let compact = DumpOptions {
        sort_keys: false,
        item_separator: ",",
        key_separator: ":",
        floats: FloatStyle::TmlUnsigned,
    };

    let mut image_index = 0;
    for (mi, m) in messages.iter().enumerate() {
        let Some(role_token) = role_token(&m.role) else {
            return Err(format!("Unknown message role: {}", m.role));
        };
        if !effort_emitted && m.role != "system" {
            emit_effort(&mut b, effort);
            effort_emitted = true;
        }

        // The header: the role token and an optional name (a tool message:
        // its name, or the name of the call it answers).
        let mut header_name = String::new();
        if m.role == "tool" {
            if !m.name.is_empty() {
                header_name.clone_from(&m.name);
            } else if !m.tool_call_id.is_empty() {
                // The template appends every match.
                for prev in messages.iter().filter(|p| p.role == "assistant") {
                    for tc in prev.tool_calls.iter().filter(|tc| tc.id == m.tool_call_id) {
                        header_name.push_str(&tc.name);
                    }
                }
            }
        } else if m.role == "assistant" && !m.name.is_empty() {
            header_name.clone_from(&m.name);
        }
        let header = |b: &mut Rendered| {
            b.control(role_token);
            if !header_name.is_empty() {
                b.plain(header_name.as_str());
            }
        };

        let assistant = m.role == "assistant";
        let has_calls = assistant && !m.tool_calls.is_empty();
        let drop_thoughts = drop_old_thinking && mi < last_user;
        let show_thought = assistant && !m.reasoning_content.is_empty() && !drop_thoughts;
        // A dropped thought behaves as if absent.
        let has_thought = show_thought;
        // Thoughts among the parts, in their place (a turn written as
        // blocks).
        let part_thought =
            assistant && !drop_thoughts && m.parts().iter().any(|p| p.kind == PartKind::Thinking);

        if !show_thought && !part_thought && assistant && options.empty_thought_for_assistants {
            header(&mut b);
            b.control(THINKING);
            b.control(END);
        }
        if show_thought {
            header(&mut b);
            b.control(THINKING);
            b.plain(m.reasoning_content.as_str());
            b.control(END);
        }

        match &m.content {
            Content::None => {}
            Content::Text(content) => {
                if !content.is_empty() || !(assistant && (has_calls || has_thought)) {
                    header(&mut b);
                    b.control(TEXT);
                    b.plain(content.as_str());
                    b.control(END);
                }
            }
            Content::Parts(parts) => {
                for part in parts {
                    match part.kind {
                        PartKind::Text => {
                            header(&mut b);
                            b.control(TEXT);
                            b.plain(part.text.as_str());
                            b.control(END);
                        }
                        PartKind::Thinking => {
                            if !assistant {
                                return Err("Thinking content is only supported for assistant \
                                            messages"
                                    .into());
                            }
                            if drop_thoughts {
                                continue;
                            }
                            header(&mut b);
                            b.control(THINKING);
                            b.plain(part.text.as_str());
                            b.control(END);
                        }
                        PartKind::Image => {
                            if m.role != "user" && m.role != "tool" {
                                return Err("Image content is only supported for user and \
                                            tool messages"
                                    .into());
                            }
                            header(&mut b);
                            b.control(IMAGE);
                            let want = options
                                .image_counts
                                .get(image_index)
                                .copied()
                                .unwrap_or(options.image_placeholders);
                            image_index += 1;
                            for _ in 0..want.max(1) {
                                b.placeholder();
                            }
                            b.control(END);
                        }
                        PartKind::Audio => {
                            return Err("Inkling 2 does not accept audio input".into());
                        }
                    }
                }
            }
        }

        if has_calls {
            for tc in &m.tool_calls {
                if !m.name.is_empty() && m.name != tc.name {
                    return Err(format!(
                        "assistant name {} does not match its tool call {}",
                        m.name, tc.name
                    ));
                }
                let mut args = Value::object();
                if !tc.arguments_json.is_empty() {
                    let Ok(parsed) = json::parse(tc.arguments_json.as_bytes()) else {
                        return Err("tool call arguments must be a parsed object, not a JSON \
                                    string; canonicalize upstream"
                            .into());
                    };
                    if parsed.truthy() {
                        if !parsed.is_object() {
                            return Err("tool call arguments must be an object".into());
                        }
                        args = parsed;
                    }
                }
                b.control(MSG_MODEL);
                b.plain(tc.name.as_str());
                b.control(INVOKE_JSON);
                let mut body = String::from("{\"name\":");
                body.push_str(&json::quote_string(&tc.name));
                body.push_str(",\"args\":{");
                // The arguments' own keys sorted; nested objects keep their
                // order.
                let mut members: Vec<&(String, Value)> = args.members().iter().collect();
                members.sort_by(|x, y| x.0.cmp(&y.0));
                for (k, (key, value)) in members.into_iter().enumerate() {
                    if k > 0 {
                        body.push(',');
                    }
                    body.push_str(&json::quote_string(key));
                    body.push(':');
                    json::dump_to(&mut body, value, &compact);
                }
                body.push_str("}}");
                b.plain(body);
                b.control(END);
            }
        }

        if assistant {
            b.control(END_SAMPLING);
        }
    }

    if !effort_emitted {
        emit_effort(&mut b, effort);
    }

    match options.generation_prefix {
        Prefix::None => {}
        Prefix::Header => b.control(MSG_MODEL),
        Prefix::HeaderText => {
            b.control(MSG_MODEL);
            b.control(TEXT);
        }
        Prefix::EmptyThought => {
            b.control(MSG_MODEL);
            b.control(THINKING);
            b.control(END);
        }
    }
    Ok(b)
}

/// `PromptTokens`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PromptTokens {
    pub ids: Vec<TokenId>,
    /// Token indices of the image placeholders.
    pub image_positions: Vec<usize>,
}

/// Renders a chat and tokenizes it: control items by their spelling, text
/// items as plain text (`RenderAndTokenize`).
pub fn render_and_tokenize(
    tokenizer: &Tokenizer,
    messages: &[Message],
    tools: &[Tool],
    options: &RenderOptions,
) -> Result<PromptTokens, String> {
    let r = render_chat(messages, tools, options)?;
    let mut out = PromptTokens::default();
    let mut images = r.image_items.iter().peekable();
    for (i, item) in r.items.iter().enumerate() {
        match item {
            Item::Control(spelling) => {
                let Some(id) = tokenizer.find_special(spelling.as_bytes()) else {
                    return Err(format!("vocabulary has no control token {spelling}"));
                };
                if images.next_if_eq(&&i).is_some() {
                    out.image_positions.push(out.ids.len());
                }
                out.ids.push(id);
            }
            Item::Text(text) => tokenizer.encode_ordinary(text.as_bytes(), &mut out.ids),
        }
    }
    Ok(out)
}
