//! Qwen tool calls as written (`ScanQwenToolCall` of Gufo 0.39.0's
//! `src/families/qwen/text/chat_template.cpp`): one call's dialect bytes,
//! before the generation parser applies the declared schema.

use gufo_generation_parse::config::{QwenCall, QwenParameter, QwenScan};

use super::{before_partial_delimiter, find, offset, trim_ascii};

/// The literals that frame a native Qwen call (`QwenToolSyntax`). The Qwen
/// chat template renders historical calls with the same spellings.
pub(crate) const CALL_OPEN: &str = "<tool_call>";
pub(crate) const CALL_CLOSE: &str = "</tool_call>";
const FUNCTION_OPEN: &str = "<function=";
pub(crate) const FUNCTION_CLOSE: &str = "</function>";
const PARAMETER_OPEN: &str = "<parameter=";
pub(crate) const PARAMETER_CLOSE: &str = "</parameter>";
/// The exact canonical opener the renderer writes. Requests constrained to
/// the native dialect admit it as an implicit reasoning boundary.
pub(crate) const NATIVE_CALL_OPEN: &str = "<tool_call>\n<function=";

/// Qwen writes a parameter as "<parameter=name>\nVALUE\n</parameter>": one
/// newline on each side is framing, everything else (a file's final newline,
/// indentation, blank lines) belongs to the value.
fn strip_framing_newlines(value: &[u8]) -> &[u8] {
    let frame: &[u8] = if value.starts_with(b"\r\n") { b"\r\n" } else { b"\n" };
    match value.strip_prefix(frame) {
        Some(inner) => inner.strip_suffix(frame).unwrap_or(inner),
        None => value,
    }
}

/// Trims `body`, then removes `tag` from its front if it starts with it.
fn consume(body: &mut &[u8], tag: &str) -> bool {
    *body = trim_ascii(body);
    match body.strip_prefix(tag.as_bytes()) {
        Some(rest) => {
            *body = rest;
            true
        }
        None => false,
    }
}

fn starts_with_newline(value: &[u8]) -> bool {
    value.starts_with(b"\n") || value.starts_with(b"\r\n")
}

/// Scans the Qwen call beginning at `text[0]`, if any. Schema
/// interpretation, argument coercion and API shaping stay with the parser.
pub(crate) fn scan_qwen_tool_call(text: &[u8]) -> QwenScan {
    let mut result = QwenScan::default();
    if !text.starts_with(CALL_OPEN.as_bytes()) {
        return result;
    }
    result.matched = true;
    let begin = CALL_OPEN.len();
    result.progress = begin;
    result.end = begin;

    let mut call = QwenCall {
        native: true,
        canonical_header: text.starts_with(NATIVE_CALL_OPEN.as_bytes()),
        ..QwenCall::default()
    };
    let mut body = trim_ascii(&text[begin..]);
    if consume(&mut body, FUNCTION_OPEN) {
        let Some(name_end) = find(body, b">", 0) else {
            return result;
        };
        call.name = trim_ascii(&body[..name_end]).to_vec();
        body = &body[name_end + 1..];
        if call.name.is_empty() {
            return result;
        }
        let mut valid = true;
        let mut canonical_parameters = call.canonical_header;
        while consume(&mut body, PARAMETER_OPEN) {
            let Some(parameter_name_end) = find(body, b">", 0) else {
                valid = false;
                break;
            };
            let spelled = body[..parameter_name_end].to_vec();
            body = &body[parameter_name_end + 1..];
            let mut close = find(body, PARAMETER_CLOSE.as_bytes(), 0);
            let framed_value = starts_with_newline(body);
            canonical_parameters &= framed_value;
            if framed_value {
                // The canonical Qwen delimiter includes the following newline.
                // A line such as "</parameter> is literal" is argument data.
                // After a canonical header, the opening frame newline cannot
                // also begin the closer: as in llama.cpp's tool grammar and
                // parser, the value runs to the first "\n</parameter>\n"
                // after it. Reading "<parameter=v>\n</parameter>\n" as an
                // empty value would split one constrained call into several
                // (#1096).
                const FRAMED_CLOSE: &[u8] = b"\n</parameter>";
                let frame = match (canonical_parameters, body.starts_with(b"\r\n")) {
                    (false, _) => 0,
                    (true, true) => 2,
                    (true, false) => 1,
                };
                let mut framed = find(body, FRAMED_CLOSE, frame);
                while let Some(at) = framed {
                    let tail = &body[at + FRAMED_CLOSE.len()..];
                    // Compact legacy headers also admit compact closers. A
                    // canonical header uses the complete delimiter: apparent
                    // tags on the same line remain argument data, as in
                    // llama.cpp.
                    if starts_with_newline(tail)
                        || (!canonical_parameters
                            && (trim_ascii(tail).starts_with(FUNCTION_CLOSE.as_bytes())
                                || trim_ascii(tail).starts_with(PARAMETER_OPEN.as_bytes())))
                    {
                        break;
                    }
                    framed = find(body, FRAMED_CLOSE, at + 1);
                }
                close = framed.map(|at| at + 1);
                // Never recover a nested example from inside an unfinished
                // value.
                result.progress = match close {
                    None => text.len(),
                    Some(close) => offset(text, body) + close + PARAMETER_CLOSE.len(),
                };
                result.end = result.progress;
            }
            let Some(close) = close.filter(|_| !spelled.is_empty()) else {
                if framed_value && !spelled.is_empty() {
                    let frame: &[u8] = if body.starts_with(b"\r\n") { b"\r\n" } else { b"\n" };
                    let mut value = &body[frame.len()..];
                    value = before_partial_delimiter(value, b"\n</parameter>\n");
                    value = before_partial_delimiter(value, b"\n</parameter>\r\n");
                    if frame == b"\r\n" {
                        value = value.strip_suffix(b"\r").unwrap_or(value);
                    }
                    call.unfinished = Some(QwenParameter {
                        name: spelled,
                        value: value.to_vec(),
                        framed: true,
                        progress: result.progress,
                    });
                }
                valid = false;
                break;
            };
            let nested = find(body, CALL_OPEN.as_bytes(), 0);
            if !starts_with_newline(body)
                && nested.is_some_and(|nested| {
                    nested < close
                        && trim_ascii(&body[nested + CALL_OPEN.len()..])
                            .starts_with(FUNCTION_OPEN.as_bytes())
                })
            {
                // Recover an unframed, unterminated legacy call at the next
                // complete opener. A literal <tool_call> alone is always
                // argument data.
                valid = false;
                break;
            }
            call.parameters.push(QwenParameter {
                name: spelled,
                value: strip_framing_newlines(&body[..close]).to_vec(),
                framed: framed_value,
                progress: result.progress,
            });
            body = &body[close + PARAMETER_CLOSE.len()..];
        }
        call.complete =
            valid && consume(&mut body, FUNCTION_CLOSE) && consume(&mut body, CALL_CLOSE);
        if call.complete {
            result.end = offset(text, body);
        }
    } else {
        // Recovery boundaries belong to the envelope, not quoted JSON data.
        // An unfinished string owns the remaining bytes, including tool tags.
        let (mut in_string, mut escaped) = (false, false);
        let mut close = 0;
        while close < body.len() {
            let byte = body[close];
            if in_string {
                if escaped {
                    escaped = false;
                } else if byte == b'\\' {
                    escaped = true;
                } else if byte == b'"' {
                    in_string = false;
                }
            } else if byte == b'"' {
                in_string = true;
            } else if body[close..].starts_with(CALL_CLOSE.as_bytes())
                || body[close..].starts_with(CALL_OPEN.as_bytes())
            {
                break;
            }
            close += 1;
        }
        result.progress = offset(text, body) + close;
        result.end = result.progress;
        if body[close..].starts_with(CALL_CLOSE.as_bytes()) {
            result.progress += CALL_CLOSE.len();
            result.end = result.progress;
            call.native = false;
            call.json_payload = trim_ascii(&body[..close]).to_vec();
            call.complete = true;
        }
    }
    result.call = Some(call);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parameter(name: &str, value: &str, framed: bool) -> (Vec<u8>, Vec<u8>, bool) {
        (name.into(), value.into(), framed)
    }

    fn parameters(call: &QwenCall) -> Vec<(Vec<u8>, Vec<u8>, bool)> {
        call.parameters
            .iter()
            .map(|parameter| (parameter.name.clone(), parameter.value.clone(), parameter.framed))
            .collect()
    }

    #[test]
    fn native_calls() {
        let text = "<tool_call>\n<function=read>\n<parameter=path>\na.txt\n\n</parameter>\n\
                    </function>\n</tool_call> after";
        let scan = scan_qwen_tool_call(text.as_bytes());
        assert!(scan.matched);
        let call = scan.call.expect("call");
        assert!(call.native && call.canonical_header && call.complete);
        assert_eq!(call.name, b"read");
        assert_eq!(parameters(&call), [parameter("path", "a.txt\n", true)]);
        assert_eq!(&text[scan.end..], " after", "the envelope ends at its closer");
        // A canonical value runs to the first complete closer (#1096).
        let text = "<tool_call>\n<function=f>\n<parameter=v>\n</parameter> literal\n\
                    </parameter>\n</function>\n</tool_call>";
        let call = scan_qwen_tool_call(text.as_bytes()).call.expect("call");
        assert!(call.complete);
        assert_eq!(parameters(&call), [parameter("v", "</parameter> literal", true)]);
        // Compact legacy spellings.
        let text = "<tool_call><function=f><parameter=a>1</parameter></function></tool_call>";
        let call = scan_qwen_tool_call(text.as_bytes()).call.expect("call");
        assert!(call.complete && !call.canonical_header);
        assert_eq!(parameters(&call), [parameter("a", "1", false)]);
    }

    #[test]
    fn unfinished_calls() {
        let text = "<tool_call>\n<function=write>\n<parameter=body>\nhello\n</param";
        let scan = scan_qwen_tool_call(text.as_bytes());
        assert_eq!(scan.progress, text.len(), "an unfinished value owns the rest");
        let call = scan.call.expect("call");
        assert!(!call.complete);
        let unfinished = call.unfinished.expect("unfinished");
        assert_eq!(unfinished.value, b"hello", "a partial closer is held back");
        assert!(unfinished.framed);
        // No call without a name.
        let scan = scan_qwen_tool_call(b"<tool_call>\n<function=");
        assert!(scan.matched && scan.call.is_none());
        assert!(!scan_qwen_tool_call(b"text").matched);
    }

    #[test]
    fn json_calls() {
        let text = r#"<tool_call>{"name":"f","arguments":{"s":"</tool_call>"}}</tool_call>x"#;
        let scan = scan_qwen_tool_call(text.as_bytes());
        let call = scan.call.expect("call");
        assert!(!call.native && call.complete);
        assert_eq!(call.json_payload, br#"{"name":"f","arguments":{"s":"</tool_call>"}}"#);
        assert_eq!(&text[scan.end..], "x");
        // An unfinished string owns the remaining bytes.
        let text = r#"<tool_call>{"name":"f","arguments":{"s":"<tool_call>"#;
        let scan = scan_qwen_tool_call(text.as_bytes());
        assert_eq!(scan.progress, text.len());
        assert!(!scan.call.expect("call").complete);
    }
}
