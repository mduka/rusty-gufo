//! The pinned DeepSeek V4 Flash 0731 conversation format
//! (`chat_template.cpp`): system text, user and tool blocks joined into one
//! user turn, assistant turns with their reasoning and DSML tool calls, the
//! tool schemas, and the reasoning-effort prompts.

use std::collections::HashMap;

use gufo_core::text::{ReasoningEffort, ReasoningOptions};
use sha2::{Digest, Sha256};

use crate::gguf::Model;
use crate::tokenizer::Vocab;

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const USER: &str = "<｜User｜>";
const ASSISTANT: &str = "<｜Assistant｜>";
const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";
const DSML: &str = "｜DSML｜";

/// The control tokens the renderer writes as framing. The tokenizer's
/// rendered-chat scan ([`Vocab::tokenize_rendered_chat`]) and its token IDs
/// come from this one table, so the two cannot disagree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlToken {
    BeginOfSentence,
    EndOfSentence,
    User,
    Assistant,
    ThinkStart,
    ThinkEnd,
    Dsml,
}

impl ControlToken {
    /// In the runtime tokenizer's order: the first spelling that matches at
    /// a position wins.
    pub const ALL: [ControlToken; 7] = [
        ControlToken::BeginOfSentence,
        ControlToken::EndOfSentence,
        ControlToken::User,
        ControlToken::Assistant,
        ControlToken::ThinkStart,
        ControlToken::ThinkEnd,
        ControlToken::Dsml,
    ];

    /// `ControlTokenText`.
    pub fn text(self) -> &'static str {
        match self {
            ControlToken::BeginOfSentence => BOS,
            ControlToken::EndOfSentence => EOS,
            ControlToken::User => USER,
            ControlToken::Assistant => ASSISTANT,
            ControlToken::ThinkStart => THINK_START,
            ControlToken::ThinkEnd => THINK_END,
            ControlToken::Dsml => DSML,
        }
    }
}

/// A byte span of the rendered prompt that holds caller-supplied text: a
/// message body, reasoning, a tool definition, or a historical tool call's
/// name or argument. Such text is tokenized as text, never as framing: a
/// `</think>` a client sends is the string the client wrote, as in
/// DeepSeek's reference encoder and the Qwen renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContentSpan {
    pub offset: usize,
    pub size: usize,
}

/// A run of ordinary text, or one control token (`PromptPiece`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptPiece<'a> {
    pub text: &'a str,
    pub control: Option<ControlToken>,
}

const HIGH_REASONING_PROMPT: &str = "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n\
You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n\
Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n";

const MAX_REASONING_PROMPT: &str = "Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.\n\
You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.\n\
Do not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.\n\n";

/// `ChatTemplateId`.
pub const CHAT_TEMPLATE_ID: &str = "deepseek-v4-flash-0731-compiled-v3";
/// `ArtifactTemplateSha256`: the embedded template this formatter implements.
pub const ARTIFACT_TEMPLATE_SHA256: &str =
    "872492071c22c8d2025238120309ffbddddb666b49f4433f55c19b69bf51af27";
/// `EncoderReferenceSha256`.
pub const ENCODER_REFERENCE_SHA256: &str =
    "abc0d26120250dda0ae077dc64aa28836026e61e970854aaeb792445e6a0dde6";

/// A tool call argument of an assistant turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolArgument {
    pub name: String,
    pub value: String,
    pub is_string: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Vec<ToolArgument>,
    pub id: String,
}

/// A message with its template role name: system, developer, user,
/// assistant, tool or function.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatTool {
    pub name: String,
    pub description: String,
    pub parameters_json: String,
    /// The complete function definition, including optional fields such as
    /// `strict`.
    pub definition_json: String,
}

/// The literal encoder options; [`resolve_chat_options`] applies the
/// user-facing defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatTemplateOptions {
    pub enable_thinking: bool,
    pub reasoning_effort: ReasoningEffort,
    pub preserve_thinking: bool,
    pub tools_present: bool,
}

impl Default for ChatTemplateOptions {
    fn default() -> Self {
        Self {
            enable_thinking: false,
            reasoning_effort: ReasoningEffort::Low,
            preserve_thinking: false,
            tools_present: false,
        }
    }
}

/// `ResolveDeepSeekChatOptions`: the user-facing defaults follow
/// DeepSeek's API (thinking enabled, high effort); explicit options override
/// them, and the checkpoint encoder itself has no default thinking mode.
pub fn resolve_chat_options(reasoning: &ReasoningOptions) -> ChatTemplateOptions {
    ChatTemplateOptions {
        enable_thinking: reasoning.enabled.unwrap_or(true),
        reasoning_effort: reasoning.effort.unwrap_or(ReasoningEffort::High),
        preserve_thinking: reasoning.preserve_thinking.unwrap_or(false),
        ..ChatTemplateOptions::default()
    }
}

#[derive(Clone, Copy)]
enum NativeEffort {
    Low,
    High,
    Max,
}

fn map_effort(effort: ReasoningEffort) -> NativeEffort {
    match effort {
        ReasoningEffort::Minimal | ReasoningEffort::Low => NativeEffort::Low,
        ReasoningEffort::Medium | ReasoningEffort::High | ReasoningEffort::XHigh => {
            NativeEffort::High
        }
        ReasoningEffort::Max => NativeEffort::Max,
    }
}

/// `DeepSeekReasoningEffortName`: the native effort after mapping.
pub fn reasoning_effort_name(effort: ReasoningEffort) -> &'static str {
    match map_effort(effort) {
        NativeEffort::Low => "low",
        NativeEffort::High => "high",
        NativeEffort::Max => "max",
    }
}

/// `GenerationPrompt`.
pub fn generation_prompt(enable_thinking: bool) -> &'static str {
    if enable_thinking {
        "<｜Assistant｜><think>"
    } else {
        "<｜Assistant｜></think>"
    }
}

/// `MarkContent`: records the text appended since `begin` as
/// caller-supplied.
fn mark_content(out: &str, begin: usize, spans: &mut Vec<ContentSpan>) {
    if out.len() > begin {
        spans.push(ContentSpan {
            offset: begin,
            size: out.len() - begin,
        });
    }
}

/// `AppendContent`.
fn push_content(out: &mut String, text: &str, spans: &mut Vec<ContentSpan>) {
    let begin = out.len();
    out.push_str(text);
    mark_content(out, begin, spans);
}

/// `AppendJsonString`: quotes and escapes like the reference encoder
/// (other control characters and non-ASCII pass through).
fn push_json_string(out: &mut String, value: &str) {
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `PythonJsonSpacing`: a space after every `:` and `,` outside strings, as
/// Python's `json.dumps` writes.
fn python_json_spacing(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + value.len() / 8);
    let (mut in_string, mut escaped) = (false, false);
    for c in value.chars() {
        out.push(c);
        if in_string {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            continue;
        }
        if c == '"' {
            in_string = true;
        } else if c == ':' || c == ',' {
            out.push(' ');
        }
    }
    out
}

fn push_tools_prompt(out: &mut String, tools: &[ChatTool], spans: &mut Vec<ContentSpan>) {
    if tools.is_empty() {
        return;
    }
    out.push_str(
        "## Tools\n\n\
You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜tool_calls>\" block like the following:\n\n\
<｜DSML｜tool_calls>\n\
<｜DSML｜invoke name=\"$TOOL_NAME\">\n\
<｜DSML｜parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜parameter>\n\
...\n\
</｜DSML｜invoke>\n\
<｜DSML｜invoke name=\"$TOOL_NAME2\">\n\
...\n\
</｜DSML｜invoke>\n\
</｜DSML｜tool_calls>\n\n\
String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n\
Otherwise, output directly after </think> with tool calls or final response.\n\n\
### Available Tool Schemas\n\n",
    );
    for (index, tool) in tools.iter().enumerate() {
        if !tool.definition_json.is_empty() {
            push_content(out, &python_json_spacing(&tool.definition_json), spans);
        } else {
            out.push_str("{\"name\": ");
            let begin = out.len();
            push_json_string(out, &tool.name);
            mark_content(out, begin, spans);
            out.push_str(", \"description\": ");
            let begin = out.len();
            push_json_string(out, &tool.description);
            mark_content(out, begin, spans);
            out.push_str(", \"parameters\": ");
            if tool.parameters_json.is_empty() {
                out.push_str("{}");
            } else {
                push_content(out, &python_json_spacing(&tool.parameters_json), spans);
            }
            out.push('}');
        }
        if index + 1 < tools.len() {
            out.push('\n');
        }
    }
    out.push_str("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
}

fn push_tool_calls(out: &mut String, calls: &[ToolCall], spans: &mut Vec<ContentSpan>) {
    if calls.is_empty() {
        return;
    }
    out.push_str("\n\n<｜DSML｜tool_calls>\n");
    for (call_index, call) in calls.iter().enumerate() {
        out.push_str("<｜DSML｜invoke name=\"");
        push_content(out, &call.name, spans);
        out.push_str("\">\n");
        for (argument_index, argument) in call.arguments.iter().enumerate() {
            out.push_str("<｜DSML｜parameter name=\"");
            push_content(out, &argument.name, spans);
            out.push_str("\" string=\"");
            out.push_str(if argument.is_string { "true" } else { "false" });
            out.push_str("\">");
            push_content(out, &argument.value, spans);
            out.push_str("</｜DSML｜parameter>");
            if argument_index + 1 < call.arguments.len() {
                out.push('\n');
            }
        }
        out.push_str("\n</｜DSML｜invoke>");
        if call_index + 1 < calls.len() {
            out.push('\n');
        }
    }
    out.push_str("\n</｜DSML｜tool_calls>");
}

fn is_user_block(role: &str) -> bool {
    matches!(role, "user" | "tool" | "function")
}

/// `RenderChat`: the conversation, tool schemas and generation prompt.
pub fn render_chat(
    messages: &[ChatMessage],
    tools: &[ChatTool],
    options: &ChatTemplateOptions,
) -> String {
    render_chat_with_spans(messages, tools, options).0
}

/// [`render_chat`], and the sorted, disjoint spans of caller-supplied text.
pub fn render_chat_with_spans(
    messages: &[ChatMessage],
    tools: &[ChatTool],
    options: &ChatTemplateOptions,
) -> (String, Vec<ContentSpan>) {
    let mut spans = Vec::new();
    let mut out = String::from(BOS);
    if options.enable_thinking {
        match map_effort(options.reasoning_effort) {
            NativeEffort::Low => {}
            NativeEffort::High => out.push_str(HIGH_REASONING_PROMPT),
            NativeEffort::Max => out.push_str(MAX_REASONING_PROMPT),
        }
    }
    let last_user_index = messages
        .iter()
        .rposition(|m| m.role == "user" || m.role == "developer")
        .unwrap_or(messages.len());
    let preserve_thinking = options.preserve_thinking || options.tools_present || !tools.is_empty();
    let mut tool_host_index = messages.len();
    if !tools.is_empty() {
        if let Some(index) = messages
            .iter()
            .position(|m| m.role == "system" || m.role == "developer")
        {
            tool_host_index = index;
        } else {
            push_tools_prompt(&mut out, tools, &mut spans);
        }
    }
    let mut tool_call_order: HashMap<&str, usize> = HashMap::new();
    let mut index = 0;
    while index < messages.len() {
        let message = &messages[index];
        let role = message.role.as_str();
        match role {
            "system" => {
                push_content(&mut out, &message.content, &mut spans);
                if index == tool_host_index {
                    if !message.content.is_empty() {
                        out.push_str("\n\n");
                    }
                    push_tools_prompt(&mut out, tools, &mut spans);
                }
            }
            "developer" => {
                if !(options.enable_thinking && !preserve_thinking && index < last_user_index) {
                    out.push_str(USER);
                    push_content(&mut out, &message.content, &mut spans);
                    if index == tool_host_index {
                        if !message.content.is_empty() {
                            out.push_str("\n\n");
                        }
                        push_tools_prompt(&mut out, tools, &mut spans);
                    }
                }
            }
            _ if is_user_block(role) => {
                let end = messages[index..]
                    .iter()
                    .position(|m| !is_user_block(&m.role))
                    .map_or(messages.len(), |n| index + n);
                // `sort_tool_results_by_call_order` of the reference encoder:
                // only the tool slots reorder, interleaved user text stays;
                // unknown IDs rank zero and ties keep arrival order.
                let mut results: Vec<&ChatMessage> = messages[index..end]
                    .iter()
                    .filter(|m| m.role != "user")
                    .collect();
                results.sort_by_key(|m| {
                    tool_call_order
                        .get(m.tool_call_id.as_str())
                        .copied()
                        .unwrap_or(0)
                });
                let mut results = results.into_iter();
                out.push_str(USER);
                for (block, next) in messages[index..end].iter().enumerate() {
                    if block > 0 {
                        out.push_str("\n\n");
                    }
                    if next.role == "user" {
                        push_content(&mut out, &next.content, &mut spans);
                    } else if let Some(result) = results.next() {
                        out.push_str("<tool_result>");
                        push_content(&mut out, &result.content, &mut spans);
                        out.push_str("</tool_result>");
                    }
                }
                index = end;
                continue;
            }
            "assistant" => {
                if !message.tool_calls.is_empty() {
                    tool_call_order.clear();
                    for (call, tool_call) in message.tool_calls.iter().enumerate() {
                        if !tool_call.id.is_empty() {
                            tool_call_order.insert(&tool_call.id, call);
                        }
                    }
                }
                out.push_str(ASSISTANT);
                if options.enable_thinking && (preserve_thinking || index > last_user_index) {
                    out.push_str(THINK_START);
                    push_content(&mut out, &message.reasoning_content, &mut spans);
                    out.push_str(THINK_END);
                } else {
                    out.push_str(THINK_END);
                }
                push_content(&mut out, &message.content, &mut spans);
                push_tool_calls(&mut out, &message.tool_calls, &mut spans);
                out.push_str(EOS);
            }
            _ => {}
        }
        index += 1;
    }
    if let Some(last) = messages.last()
        && matches!(
            last.role.as_str(),
            "user" | "developer" | "tool" | "function"
        )
    {
        out.push_str(generation_prompt(options.enable_thinking));
    }
    (out, spans)
}

/// `SplitControlTokens`: splits a rendered prompt at control-token
/// spellings, in the runtime tokenizer's order, except that a spelling
/// overlapping a content span stays ordinary text. Text runs are delimited
/// only by control tokens, so a prompt without such spellings in its
/// content splits exactly as the tokenizer's full scan does.
pub fn split_control_tokens<'a>(
    rendered: &'a str,
    content_spans: &[ContentSpan],
) -> Vec<PromptPiece<'a>> {
    let bytes = rendered.as_bytes();
    let mut pieces = Vec::new();
    let mut text_begin = 0;
    let mut position = 0;
    let mut span = 0;
    while position < bytes.len() {
        let Some(control) = ControlToken::ALL
            .into_iter()
            .find(|control| bytes[position..].starts_with(control.text().as_bytes()))
        else {
            position += 1;
            continue;
        };
        let end = position + control.text().len();
        while span < content_spans.len()
            && (content_spans[span].size == 0
                || content_spans[span].offset + content_spans[span].size <= position)
        {
            span += 1;
        }
        if span < content_spans.len() && content_spans[span].offset < end {
            position += 1; // Caller-supplied spelling: ordinary text.
            continue;
        }
        // Every cut lies at the start or end of a control spelling, which
        // begins with a non-continuation byte: a character boundary.
        if position > text_begin {
            pieces.push(PromptPiece {
                text: &rendered[text_begin..position],
                control: None,
            });
        }
        pieces.push(PromptPiece {
            text: &rendered[position..end],
            control: Some(control),
        });
        position = end;
        text_begin = end;
    }
    if text_begin < bytes.len() {
        pieces.push(PromptPiece {
            text: &rendered[text_begin..],
            control: None,
        });
    }
    pieces
}

/// `Model::EncodeChat` with messages: the rendered conversation, its
/// framing as control tokens and caller text as ordinary text, even where
/// that text spells a control token.
pub fn encode_chat(
    vocab: &Vocab,
    messages: &[ChatMessage],
    tools: &[ChatTool],
    options: &ChatTemplateOptions,
) -> Vec<i32> {
    let (rendered, spans) = render_chat_with_spans(messages, tools, options);
    let mut tokens = Vec::new();
    for piece in split_control_tokens(&rendered, &spans) {
        match piece.control {
            Some(control) => tokens.push(vocab.control(control)),
            None => vocab.tokenize(piece.text.as_bytes(), &mut tokens),
        }
    }
    tokens
}

/// `ValidateGgufTemplate`: refuses an artifact whose embedded template is
/// not the pinned converter version this formatter implements.
pub fn validate_gguf_template(model: &Model) -> Result<(), String> {
    if model.get_string("general.architecture") != Some(b"deepseek4".as_slice()) {
        return Err("DeepSeek V4 Flash artifact has unexpected architecture".into());
    }
    let wanted = b"DeepSeek V4 Flash";
    if !model
        .get_string("general.name")
        .is_some_and(|name| name.windows(wanted.len()).any(|w| w == wanted))
    {
        return Err("DeepSeek artifact is not the supported V4 Flash revision".into());
    }
    let template = model
        .get_string("tokenizer.chat_template")
        .filter(|t| !t.is_empty())
        .ok_or("DeepSeek GGUF is missing tokenizer.chat_template metadata")?;
    let actual: String = Sha256::digest(template)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if actual != ARTIFACT_TEMPLATE_SHA256 {
        return Err(format!(
            "DeepSeek GGUF chat template SHA-256 is not the pinned 0731 artifact version: {actual}"
        ));
    }
    Ok(())
}
