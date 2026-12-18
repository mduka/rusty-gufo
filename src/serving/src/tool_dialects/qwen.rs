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
pub(crate) const PARAMETER_OPEN: &str = "<parameter=";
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
/// With `verbatim_values`, for a model whose values carry no framing
/// newlines (`<parameter=k>VALUE</parameter>`, as MiMo writes them), every
/// value runs to the first "</parameter>" and keeps all its bytes (Gufo
/// #2023).
pub(crate) fn scan_qwen_tool_call(text: &[u8], verbatim_values: bool) -> QwenScan {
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
            let framed_value = !verbatim_values && starts_with_newline(body);
            canonical_parameters &= framed_value;
            let close = if framed_value {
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
                let mut close = framed.map(|at| at + 1);
                // A compact header also admits a compact closer right after
                // the value, "<parameter=k>\nVALUE</parameter></function>",
                // as vLLM's and SGLang's Qwen parsers read it. The first one
                // ends the value, which never runs into a later call (Gufo
                // #2020, #2023).
                if !canonical_parameters {
                    let mut compact = find(body, PARAMETER_CLOSE.as_bytes(), 0);
                    while let Some(at) = compact.filter(|&at| close.is_none_or(|close| at < close))
                    {
                        let tail = trim_ascii(&body[at + PARAMETER_CLOSE.len()..]);
                        if tail.starts_with(FUNCTION_CLOSE.as_bytes())
                            || tail.starts_with(PARAMETER_OPEN.as_bytes())
                        {
                            break;
                        }
                        compact = find(body, PARAMETER_CLOSE.as_bytes(), at + 1);
                    }
                    if let Some(compact) = compact {
                        close = Some(close.map_or(compact, |close| close.min(compact)));
                    }
                }
                // Never recover a nested example from inside an unfinished
                // value.
                result.progress = match close {
                    None => text.len(),
                    Some(close) => offset(text, body) + close + PARAMETER_CLOSE.len(),
                };
                result.end = result.progress;
                close
            } else {
                find(body, PARAMETER_CLOSE.as_bytes(), 0)
            };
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
            // Only unframed values can contain a recovery opener before
            // close (Gufo #1750).
            if !framed_value
                && find(&body[..close], CALL_OPEN.as_bytes(), 0).is_some_and(|nested| {
                    trim_ascii(&body[nested + CALL_OPEN.len()..])
                        .starts_with(FUNCTION_OPEN.as_bytes())
                })
            {
                // Recover an unframed, unterminated legacy call at the next
                // complete opener. A literal <tool_call> alone is always
                // argument data.
                valid = false;
                break;
            }
            let value = if verbatim_values {
                &body[..close]
            } else {
                strip_framing_newlines(&body[..close])
            };
            call.parameters.push(QwenParameter {
                name: spelled,
                value: value.to_vec(),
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
        let scan = scan_qwen_tool_call(text.as_bytes(), false);
        assert!(scan.matched);
        let call = scan.call.expect("call");
        assert!(call.native && call.canonical_header && call.complete);
        assert_eq!(call.name, b"read");
        assert_eq!(parameters(&call), [parameter("path", "a.txt\n", true)]);
        assert_eq!(&text[scan.end..], " after", "the envelope ends at its closer");
        // A canonical value runs to the first complete closer (#1096).
        let text = "<tool_call>\n<function=f>\n<parameter=v>\n</parameter> literal\n\
                    </parameter>\n</function>\n</tool_call>";
        let call = scan_qwen_tool_call(text.as_bytes(), false).call.expect("call");
        assert!(call.complete);
        assert_eq!(parameters(&call), [parameter("v", "</parameter> literal", true)]);
        // Compact legacy spellings.
        let text = "<tool_call><function=f><parameter=a>1</parameter></function></tool_call>";
        let call = scan_qwen_tool_call(text.as_bytes(), false).call.expect("call");
        assert!(call.complete && !call.canonical_header);
        assert_eq!(parameters(&call), [parameter("a", "1", false)]);
    }

    /// A compact closer ends a value that opens with a framing newline
    /// instead of running into a later call; verbatim values keep every
    /// byte up to the first "</parameter>" (Gufo #2020, #2023).
    #[test]
    fn compact_and_verbatim_values() {
        let text = "<tool_call><function=f><parameter=text>\nfirst</parameter></function>\
                    </tool_call><tool_call><function=f><parameter=text>\nsecond\n\
                    </parameter></function></tool_call>";
        let end = text.find("</tool_call>").expect("close") + "</tool_call>".len();
        let scan = scan_qwen_tool_call(text.as_bytes(), false);
        assert_eq!(scan.end, end, "the first call ends at its own closer");
        let call = scan.call.expect("call");
        assert!(call.complete);
        assert_eq!(parameters(&call), [parameter("text", "first", true)]);
        let scan = scan_qwen_tool_call(text.as_bytes(), true);
        assert_eq!(scan.end, end);
        assert_eq!(parameters(&scan.call.expect("call")), [parameter("text", "\nfirst", false)]);
        // A "</parameter>" followed by neither closer stays data.
        let text = "<tool_call><function=f><parameter=text>\na</parameter>b\n</parameter>\n\
                    </function></tool_call>";
        let call = scan_qwen_tool_call(text.as_bytes(), false).call.expect("call");
        assert_eq!(parameters(&call), [parameter("text", "a</parameter>b", true)]);
        // Verbatim framing newlines are data.
        let text = "<tool_call><function=f><parameter=text>\n\n</parameter>\
                    <parameter=count>\n7\n</parameter></function></tool_call>";
        let call = scan_qwen_tool_call(text.as_bytes(), true).call.expect("call");
        assert_eq!(
            parameters(&call),
            [parameter("text", "\n\n", false), parameter("count", "\n7\n", false)]
        );
    }

    #[test]
    fn unfinished_calls() {
        let text = "<tool_call>\n<function=write>\n<parameter=body>\nhello\n</param";
        let scan = scan_qwen_tool_call(text.as_bytes(), false);
        assert_eq!(scan.progress, text.len(), "an unfinished value owns the rest");
        let call = scan.call.expect("call");
        assert!(!call.complete);
        let unfinished = call.unfinished.expect("unfinished");
        assert_eq!(unfinished.value, b"hello", "a partial closer is held back");
        assert!(unfinished.framed);
        // No call without a name.
        let scan = scan_qwen_tool_call(b"<tool_call>\n<function=", false);
        assert!(scan.matched && scan.call.is_none());
        assert!(!scan_qwen_tool_call(b"text", false).matched);
    }

    #[test]
    fn json_calls() {
        let text = r#"<tool_call>{"name":"f","arguments":{"s":"</tool_call>"}}</tool_call>x"#;
        let scan = scan_qwen_tool_call(text.as_bytes(), false);
        let call = scan.call.expect("call");
        assert!(!call.native && call.complete);
        assert_eq!(call.json_payload, br#"{"name":"f","arguments":{"s":"</tool_call>"}}"#);
        assert_eq!(&text[scan.end..], "x");
        // An unfinished string owns the remaining bytes.
        let text = r#"<tool_call>{"name":"f","arguments":{"s":"<tool_call>"#;
        let scan = scan_qwen_tool_call(text.as_bytes(), false);
        assert_eq!(scan.progress, text.len());
        assert!(!scan.call.expect("call").complete);
    }

    /// The canonical renderer spelling, "<parameter=name>\nVALUE\n</parameter>\n",
    /// and the offsets just past each parameter's own "</parameter>"
    /// (`BuildFramedCall`).
    fn framed_call(function: &str, parameters: &[(&str, &str)]) -> (String, Vec<usize>) {
        let mut text = format!("<tool_call>\n<function={function}>");
        let mut closer_end = Vec::new();
        for (name, value) in parameters {
            text += &format!("<parameter={name}>\n{value}\n</parameter>");
            closer_end.push(text.len());
            text.push('\n');
        }
        text += "</function>\n</tool_call>";
        (text, closer_end)
    }

    fn scanned(progress: usize, end: usize, call: QwenCall) -> QwenScan {
        QwenScan { matched: true, progress, end, call: Some(call) }
    }

    fn call(name: &str, canonical_header: bool, complete: bool) -> QwenCall {
        QwenCall {
            name: name.into(),
            native: true,
            canonical_header,
            complete,
            ..QwenCall::default()
        }
    }

    fn value(name: &str, value: &str, framed: bool, progress: usize) -> QwenParameter {
        QwenParameter { name: name.into(), value: value.into(), framed, progress }
    }

    /// The scanner's documented results, hand-derived from the dialect's
    /// rules and byte-counted layouts: the opener probe runs only over an
    /// unframed value and gives the same scans as the probe over the whole
    /// remaining text did (`qwen_tool_call_scan_test.cpp` of Gufo #1750).
    #[test]
    fn contract_corpus() {
        let scan = |text: &str| scan_qwen_tool_call(text.as_bytes(), false);
        // C1: each framed parameter's progress lands just past its own
        // closer; the scan's progress is the last parameter's.
        let values = [("path", "a.c"), ("mode", "w"), ("content", "ABC")];
        let (text, closer_end) = framed_call("write_file", &values);
        let mut want = call("write_file", true, true);
        want.parameters = values
            .iter()
            .zip(&closer_end)
            .map(|(&(name, text), &at)| value(name, text, true, at))
            .collect();
        assert_eq!(scan(&text), scanned(closer_end[2], text.len(), want), "C1");
        // C2: a literal "<tool_call><function=..." inside a framed value is
        // argument data.
        // C3: a "</parameter>" line inside a framed value is data.
        for (case, data) in [
            ("C2", "use <tool_call><function=x> for calls"),
            ("C3", "first\n</parameter> is literal"),
        ] {
            let (text, closer_end) = framed_call("get", &[("v", data)]);
            let mut want = call("get", true, true);
            want.parameters = vec![value("v", data, true, closer_end[0])];
            assert_eq!(scan(&text), scanned(closer_end[0], text.len(), want), "{case}");
        }
        // C4: an empty framed value "<parameter=v>\n</parameter>" is not a
        // value (#1096); the value runs on, unfinished.
        let text =
            "<tool_call>\n<function=f><parameter=v>\n</parameter>\n</function>\n</tool_call>";
        let mut want = call("f", true, false);
        want.unfinished =
            Some(value("v", "</parameter>\n</function>\n</tool_call>", true, text.len()));
        assert_eq!(scan(text), scanned(text.len(), text.len(), want), "C4");
        // C5: an unframed legacy call keeps the scan's progress at the
        // opener.
        let text =
            "<tool_call><function=get><parameter=loc>here</parameter></function></tool_call>";
        let mut want = call("get", false, true);
        want.parameters = vec![value("loc", "here", false, 11)];
        assert_eq!(scan(text), scanned(11, text.len(), want), "C5");
        // C6: an unframed, unterminated call with a complete opener inside
        // its value is dropped for recovery at that opener.
        let text = "<tool_call><function=get><parameter=loc>see <tool_call><function=\
                    nested></parameter></function></tool_call>";
        assert_eq!(scan(text), scanned(11, 11, call("get", false, false)), "C6");
        // C7: an opener past the value's close leaves the parameter.
        let text = "<tool_call><function=get><parameter=loc>here</parameter></function> \
                    <tool_call><function=nested><parameter=x>y</parameter></function></tool_call>";
        let mut want = call("get", false, false);
        want.parameters = vec![value("loc", "here", false, 11)];
        assert_eq!(scan(text), scanned(11, 11, want), "C7");
        // C8: a literal <tool_call> alone is argument data.
        let text = "<tool_call><function=get><parameter=loc>see <tool_call> alone</parameter>\
                    </function></tool_call>";
        let mut want = call("get", false, true);
        want.parameters = vec![value("loc", "see <tool_call> alone", false, 11)];
        assert_eq!(scan(text), scanned(11, text.len(), want), "C8");
        // C9: no parameter closes; nothing is stored.
        let text = "<tool_call><function=get><parameter=loc>open <tool_call><function=two>";
        assert_eq!(scan(text), scanned(11, 11, call("get", false, false)), "C9");
        // C10: an unfinished framed value owns the rest.
        let text = "<tool_call>\n<function=get><parameter=v>\nbig unfinished tail";
        let mut want = call("get", true, false);
        want.unfinished = Some(value("v", "big unfinished tail", true, text.len()));
        assert_eq!(scan(text), scanned(text.len(), text.len(), want), "C10");
        // C11, C12: the JSON form ends at the envelope close outside its
        // strings.
        for (case, text, payload) in [
            ("C11", r#"<tool_call>{"a": 1}</tool_call>"#, r#"{"a": 1}"#),
            ("C12", r#"<tool_call>{"v": "</tool_call>"}</tool_call>"#, r#"{"v": "</tool_call>"}"#),
        ] {
            let want =
                QwenCall { complete: true, json_payload: payload.into(), ..QwenCall::default() };
            assert_eq!(scan(text), scanned(text.len(), text.len(), want), "{case}");
        }
        // C13: no envelope, no match.
        assert_eq!(scan("plain text"), QwenScan::default(), "C13");
        // C14: a compact header with a framed value and a compact closer; the
        // unframed parameter after it inherits its progress.
        let text = "<tool_call><function=g><parameter=a>\nx\n</parameter><parameter=b>y</parameter>\
                    </function></tool_call>";
        let closer_end = 11 + 12 + 13 + 3 + 12;
        let mut want = call("g", false, true);
        want.parameters =
            vec![value("a", "x", true, closer_end), value("b", "y", false, closer_end)];
        assert_eq!(scan(text), scanned(closer_end, text.len(), want), "C14");
        // C15: CRLF framing under a CRLF header strips "\r\n" on both sides;
        // the header is not the canonical spelling.
        let text = "<tool_call>\r\n<function=f><parameter=v>\r\nline\r\n</parameter>\r\n</function>\
                    \r\n</tool_call>";
        let closer_end = 11 + 2 + 12 + 13 + 2 + 4 + 2 + 12;
        let mut want = call("f", false, true);
        want.parameters = vec![value("v", "line", true, closer_end)];
        assert_eq!(scan(text), scanned(closer_end, text.len(), want), "C15");
    }

    /// A streamed canonical call re-scanned over every accumulated prefix,
    /// as the streaming parser does: closed framed parameters before a long
    /// unfinished value keep their results, and the value is held back by
    /// the documented rule (the sweep of Gufo #1750's test, at 64 KiB).
    #[test]
    fn streamed_prefixes() {
        let content: String = (0..65536)
            .map(|i| if i % 64 == 63 { '\n' } else { char::from(b'a' + ((i / 64 + i) % 26) as u8) })
            .chain(['z'])
            .collect();
        let mut text = String::from("<tool_call>\n<function=write_file>");
        let mut closed = Vec::new();
        for i in 0..8 {
            text += &format!("<parameter=s{i}>\nval{i}\n</parameter>");
            closed.push(value(&format!("s{i}"), &format!("val{i}"), true, text.len()));
            text.push('\n');
        }
        text += "<parameter=content>\n";
        let frame = text.len() - 1;
        text += &content;
        text += "\n</parameter>";
        let content_closer_end = text.len();
        text += "\n</function>\n</tool_call>";
        let mut prefix = 0;
        while prefix < text.len() {
            prefix = (prefix + 4096).min(text.len());
            let scan = scan_qwen_tool_call(&text.as_bytes()[..prefix], false);
            let mut want = call("write_file", true, prefix == text.len());
            want.parameters = closed.clone();
            if prefix == text.len() {
                want.parameters.push(value("content", &content, true, content_closer_end));
                assert_eq!(scan, scanned(content_closer_end, prefix, want), "whole call");
            } else {
                let mut held = &text.as_bytes()[frame + 1..prefix];
                held = before_partial_delimiter(held, b"\n</parameter>\n");
                held = before_partial_delimiter(held, b"\n</parameter>\r\n");
                want.unfinished = Some(QwenParameter {
                    name: b"content".to_vec(),
                    value: held.to_vec(),
                    framed: true,
                    progress: prefix,
                });
                assert_eq!(scan, scanned(prefix, prefix, want), "prefix {prefix}");
            }
        }
    }
}
