//! The Inkling 2 tool-call dialect's literals (`text/tool_dialect.hpp`); its
//! output-block parser (`text/tool_dialect.cpp`) is gufo-serve's
//! `tool_dialects::inkling2`, which scans the streamed text. The model writes a
//! turn as blocks, each closed by `<|end_message|>`:
//!
//! ```text
//! <|message_model|><|content_thinking|>REASONING<|end_message|>
//! <|message_model|><|content_text|>ANSWER<|end_message|>
//! <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
//! ```
//!
//! and ends with `<|content_model_end_sampling|>` (end of sequence). Calls
//! come last; several calls are several blocks. Texts are bytes, as the
//! C++ `std::string_view`s, so a text may end inside a character.

/// The dialect's identifier (`kId`).
pub const ID: &str = "inkling2-json";

pub const HEADER: &str = "<|message_model|>";
pub const THINKING: &str = "<|content_thinking|>";
pub const CONTENT_TEXT: &str = "<|content_text|>";
pub const INVOKE_JSON: &str = "<|content_invoke_tool_json|>";
pub const END_MESSAGE: &str = "<|end_message|>";
pub const END_SAMPLING: &str = "<|content_model_end_sampling|>";

/// Reasoning budget tags: control tokens, one token each.
pub const BUDGET_START: &str = "<|content_thinking|>";
pub const BUDGET_FORCED_END: &str = "<|end_message|>";
/// Literal reasoning delimiters in the generated text.
pub const REASONING_OPEN: &str = "<|message_model|><|content_thinking|>";
pub const REASONING_CLOSE: &str = "<|end_message|><|message_model|><|content_text|>";

/// The call openers (`kMarkers`).
pub const MARKERS: [&str; 1] = [HEADER];
/// The framing after a call (`kClosers`).
pub const CLOSERS: [&str; 1] = [END_MESSAGE];
