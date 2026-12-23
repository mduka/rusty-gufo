//! The model's own spelling of tool calls and reasoning, for Gufo's grammars
//! (`loom_dialect.hpp`).
//!
//! A package's chat program reads the model's native output (its tool-call
//! syntax, its reasoning markers) and the runner publishes it as the
//! canonical markup Gufo parses. Grammars constrain the model's tokens, so
//! on the host-sampling path they must be written in the native spelling.
//! The package names it in its llm_config.json (`chat.call_format`,
//! `chat.think_open` / `think_end`, ...), which model.json lists so
//! loom-fetch delivers it. This file maps those to the grammar compiler's
//! `ToolSyntax` and to the reasoning markers a grammar uses; a package
//! without tool calls has no syntax, and its tool requests stay
//! unconstrained.

use gufo_core::json::Value;
use gufo_core::json_constraint::{TaggedArguments, ToolFormat, ToolSyntax, ValueSyntax};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NativeDialect {
    /// The package declared its dialect.
    pub known: bool,
    pub call_format: String,
    /// The native call syntax; `None` when the grammars cannot spell it.
    pub tools: Option<ToolSyntax>,
    /// The raw markers around reasoning; an empty open means the package
    /// does not reason (no reasoning phase in grammars).
    pub reasoning_open: String,
    pub reasoning_close: String,
    /// Framing the model writes between the end of reasoning and the next
    /// channel (OpenAI harmony starts a new assistant message), and the
    /// channel a JSON answer lives in.
    pub after_reasoning: String,
    pub answer_channel: String,
    /// Glimmer's channel format.
    pub atem: bool,
    /// A lazy grammar cannot tell this format's calls from its other output
    /// where it starts, so automatic tool use stays on the device (the
    /// package parses the calls); required and named calls are still
    /// constrained.
    pub auto_on_device: bool,
    /// The model reasons whatever the request says (`chat.thinking`
    /// `always`).
    pub always_reasons: bool,
}

/// The dialect of `chat`, the "chat" object of the package's
/// llm_config.json (`NativeDialectOf`).
pub fn native_dialect_of(chat: &Value) -> NativeDialect {
    let mut dialect = NativeDialect {
        known: true,
        call_format: chat.member_str("call_format", ""),
        ..NativeDialect::default()
    };
    match dialect.call_format.as_str() {
        // <tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>
        "qwen_xml" => dialect.tools = ToolFormat::Qwen.syntax().cloned(),
        // <tool_call>\n{"name": "NAME", "arguments": {...}}\n</tool_call>
        "hermes" => {
            dialect.tools = Some(ToolSyntax {
                open: "<tool_call>".into(),
                name_prefix: "\n{\"name\": \"".into(),
                name_suffix: "\", \"arguments\": ".into(),
                close: "}\n</tool_call>".into(),
                name_delimiters: "\"".into(),
                ..ToolSyntax::default()
            });
        }
        // <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>
        // as the package's template (and so its history) spells it: no line
        // breaks.
        "glm" => {
            dialect.tools = Some(ToolSyntax {
                open: "<tool_call>".into(),
                close: "</tool_call>".into(),
                name_delimiters: "<".into(),
                tagged: Some(TaggedArguments {
                    parameter_open: "<arg_key>".into(),
                    raw_value_open: "</arg_key><arg_value>".into(),
                    typed_value_open: "</arg_key><arg_value>".into(),
                    value_close: "</arg_value>".into(),
                    parameter_separator: String::new(),
                }),
                ..ToolSyntax::default()
            });
        }
        // <|tool_call>call:NAME{key:<|"|>v<|"|>,n:3}<tool_call|> (keys
        // sorted, bare)
        "gemma4" => {
            dialect.tools = Some(ToolSyntax {
                open: "<|tool_call>".into(),
                name_prefix: "call:".into(),
                close: "<tool_call|>".into(),
                name_delimiters: "{".into(),
                values: ValueSyntax {
                    string_open: "<|\"|>".into(),
                    string_close: "<|\"|>".into(),
                    bare_keys: true,
                    whitespace: false,
                    sorted_keys: true,
                    any_order_root: false,
                    keyword_root: false,
                },
                ..ToolSyntax::default()
            });
        }
        // After the analysis channel (and its <|end|>), a new assistant
        // message:
        //   <|start|>assistant<|channel|>commentary to=functions.NAME
        //   <|constrain|>json<|message|>{...}<|call|>
        // A model that skips analysis starts at <|channel|>, as the prompt
        // ends in <|start|>assistant, so <|start|>assistant belongs to the
        // reasoning close.
        "harmony" => {
            dialect.tools = Some(ToolSyntax {
                open: "<|channel|>commentary".into(),
                name_prefix: " to=functions.".into(),
                name_suffix: " <|constrain|>json<|message|>".into(),
                close: "<|call|>".into(),
                name_delimiters: " ".into(),
                ..ToolSyntax::default()
            });
            dialect.after_reasoning = "<|start|>assistant".into();
            // gpt-oss may also write the recipient before the channel (the
            // order its template renders history in); the package's parser
            // reads either.
            dialect.auto_on_device = true;
            dialect.answer_channel = "<|channel|>final<|message|>".into();
        }
        // Llama 3.x: {"name": "NAME", "parameters": {...}}
        // (chat.call_arguments_key)
        "json" => {
            dialect.tools = Some(ToolSyntax {
                open: "{\"name\": \"".into(),
                name_suffix: format!(
                    "\", \"{}\": ",
                    chat.member_str("call_arguments_key", "arguments")
                ),
                close: "}".into(),
                name_delimiters: "\"".into(),
                ..ToolSyntax::default()
            });
        }
        // LFM2: <|tool_call_start|>[NAME(k='v', n=3), OTHER()]<|tool_call_end|>
        // One list holds every call (chat.calls_open ... chat.calls_close);
        // the arguments are Python keyword arguments.
        "pythonic" => {
            dialect.tools = Some(ToolSyntax {
                open: chat.member_str("calls_open", "<|tool_call_start|>["),
                name_suffix: "(".into(),
                close: ")".into(),
                call_separator: chat.member_str("call_separator", ", "),
                block_close: chat.member_str("calls_close", "]<|tool_call_end|>"),
                name_delimiters: "( ".into(),
                values: ValueSyntax {
                    string_open: "'".into(),
                    string_close: "'".into(),
                    keyword_root: true,
                    ..ValueSyntax::default()
                },
                ..ToolSyntax::default()
            });
        }
        // Inkling 2: each call is its own model message that names the
        // function, then names it again in compact JSON with its arguments
        // under "args":
        //   <|message_model|>NAME<|content_invoke_tool_json|>
        //   {"name":"NAME","args":{...}}<|end_message|>
        "inkling2" => {
            dialect.tools = Some(ToolSyntax {
                open: "<|message_model|>".into(),
                name_suffix: chat.member_str("call_marker", "<|content_invoke_tool_json|>"),
                repeat_prefix: "{\"name\":\"".into(),
                repeat_suffix: "\",\"args\":".into(),
                close: "}<|end_message|>".into(),
                name_delimiters: "<\"".into(),
                values: ValueSyntax { whitespace: false, ..ValueSyntax::default() },
                ..ToolSyntax::default()
            });
            // Every Inkling message, text and thinking included, starts with
            // <|message_model|>.
            dialect.auto_on_device = true;
        }
        // Glimmer's channel format. After the generation prompt
        // (<|start|>assistant) a call is addressed to its function and
        // written as an XML block that names the function again; the next
        // call opens a new message:
        //   to=NAME<|message|><atem:function_calls>\n<atem:invoke name="NAME">\n
        //   <atem:parameter name="K">V</atem:parameter>\n</atem:invoke>\n</atem:function_calls>
        //   <|eom|><|start|>assistant to=NEXT<|message|>...
        // Reasoning is `to=self<|message|>...` and ends where the next message
        // header starts, so the grammar's reasoning close is the header's
        // start.
        "atem" => {
            dialect.tools = Some(ToolSyntax {
                open: " to=".into(),
                name_suffix: "<|message|>".into(),
                repeat_prefix: "<atem:function_calls>\n<atem:invoke name=\"".into(),
                repeat_suffix: "\">\n".into(),
                close: "</atem:invoke>\n</atem:function_calls>".into(),
                call_separator: "<|eom|><|start|>assistant".into(),
                name_delimiters: "<\" ".into(),
                tagged: Some(TaggedArguments {
                    parameter_open: "<atem:parameter name=\"".into(),
                    raw_value_open: "\">".into(),
                    typed_value_open: "\">".into(),
                    value_close: "</atem:parameter>\n".into(),
                    parameter_separator: String::new(),
                }),
                ..ToolSyntax::default()
            });
            dialect.atem = true;
            // The call header (" to=NAME") starts like the answer's
            // (" to=user").
            dialect.auto_on_device = true;
        }
        // none (no tool calls): no descriptor.
        _ => {}
    }
    dialect.always_reasons = chat.member_str("thinking", "") == "always";
    let open = chat.member_str("think_open", "");
    if chat.member_str("thinking", "never") != "never" && !open.is_empty() {
        dialect.reasoning_open = open;
        dialect.reasoning_close = chat.member_str("think_end", "</think>");
        if dialect.atem {
            // The prompt ends in "<|start|>assistant": reasoning is addressed
            // to self and ends at the next message header.
            dialect.reasoning_open = " to=self<|message|>".into();
            dialect.reasoning_close = "<|start|>assistant".into();
            dialect.answer_channel = " to=user<|message|>".into();
        }
    }
    dialect
}

#[cfg(test)]
mod tests {
    use super::*;
    use gufo_core::json;

    #[test]
    fn dialects_follow_the_package() {
        let qwen = native_dialect_of(
            &json::parse_str(
                r#"{"call_format":"qwen_xml","think_open":"<think>\n","think_end":"</think>","thinking":"toggle"}"#,
            )
            .unwrap(),
        );
        assert!(qwen.known);
        assert_eq!(qwen.tools.as_ref(), ToolFormat::Qwen.syntax());
        assert_eq!(qwen.reasoning_open, "<think>\n");
        assert_eq!(qwen.reasoning_close, "</think>");
        assert!(!qwen.always_reasons);

        let gemma = native_dialect_of(
            &json::parse_str(
                r#"{"call_format":"gemma4","think_open":"<|channel>thought\n","think_end":"<channel|>","thinking":"toggle"}"#,
            )
            .unwrap(),
        );
        assert_eq!(gemma.tools.as_ref(), ToolFormat::Gemma4.syntax());
        assert_eq!(gemma.reasoning_close, "<channel|>");

        let harmony = native_dialect_of(
            &json::parse_str(
                r#"{"call_format":"harmony","think_open":"<|channel|>analysis<|message|>","think_end":"<|end|>","thinking":"always"}"#,
            )
            .unwrap(),
        );
        assert_eq!(harmony.tools.as_ref().unwrap().close, "<|call|>");
        assert!(harmony.always_reasons);
        assert_eq!(harmony.after_reasoning, "<|start|>assistant");
        assert!(harmony.auto_on_device);
        assert!(!qwen.auto_on_device && !gemma.auto_on_device);

        let never = native_dialect_of(
            &json::parse_str(r#"{"call_format":"json","think_open":"<think>"}"#).unwrap(),
        );
        assert!(never.reasoning_open.is_empty(), "thinking defaults to never");

        let atem = native_dialect_of(
            &json::parse_str(r#"{"call_format":"atem","think_open":"x","thinking":"toggle"}"#)
                .unwrap(),
        );
        assert!(atem.atem);
        assert!(atem.auto_on_device);
        assert_eq!(atem.reasoning_open, " to=self<|message|>");
        assert_eq!(atem.answer_channel, " to=user<|message|>");
    }
}
