//! DeepSeek's DSML tool calls (`ScanDeepSeekToolCalls` of Gufo 0.39.0's
//! `src/models/deepseek_v4_flash/tool_calls.cpp` and its dialect
//! registration in `extension.cpp`): invocations and their enclosing call
//! blocks as written, before the generation parser applies the schemas.

use gufo_generation_parse::config::{DialectScan, ScannedArgument, ScannedCall};

use super::{before_partial_delimiter, find, offset, trim_ascii};

/// The canonical block opener (`DeepSeekToolSyntax::kCallsOpen`).
pub(crate) const CALLS_OPEN: &str = "<｜DSML｜tool_calls>";
/// The template's separator before the block, as in llama.cpp's
/// `TC_SEPARATOR` + `FC_START`.
pub(crate) const CALLS_OPEN_WITH_SEPARATOR: &str = "\n\n<｜DSML｜tool_calls>";
/// The canonical block opener followed by the renderer's first invocation
/// header, as the native constrained grammar admits it.
const NATIVE_CALL_OPEN: &str = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"";
const NATIVE_CALL_OPEN_WITH_SEPARATOR: &str = "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"";
const INVOKE_OPENS: [&str; 4] =
    ["<｜DSML｜invoke", "<DSML｜invoke", "<｜DS｜invoke", "<DS｜invoke"];
const INVOKE_CLOSES: [&str; 4] =
    ["</｜DSML｜invoke>", "</DSML｜invoke>", "</｜DS｜invoke>", "</DS｜invoke>"];
const PARAMETER_OPENS: [&str; 4] =
    ["<｜DSML｜parameter", "<DSML｜parameter", "<｜DS｜parameter", "<DS｜parameter"];
const PARAMETER_CLOSES: [&str; 4] =
    ["</｜DSML｜parameter>", "</DSML｜parameter>", "</｜DS｜parameter>", "</DS｜parameter>"];

/// The dialect's openers. As in llama.cpp, DeepSeek content is everything
/// outside its native call block, which ends the output: there is no echo
/// to strip, and client envelope syntax the model writes stays visible text.
pub(crate) const MARKERS: [&str; 2] = [CALLS_OPEN_WITH_SEPARATOR, CALLS_OPEN];
pub(crate) const REASONING_MARKERS: [&str; 2] = [NATIVE_CALL_OPEN_WITH_SEPARATOR, NATIVE_CALL_OPEN];

/// The value of `name="..."` in `tag`.
fn attribute(tag: &[u8], name: &str) -> Option<Vec<u8>> {
    let mut prefix = name.as_bytes().to_vec();
    prefix.extend_from_slice(b"=\"");
    let start = find(tag, &prefix, 0)? + prefix.len();
    let end = find(tag, b"\"", start)?;
    Some(tag[start..end].to_vec())
}

fn is_json(value: &[u8]) -> bool {
    gufo_core::json::parse(value).is_ok()
}

/// Scans DeepSeek invocations and their enclosing call blocks. `markers` are
/// the dialect openers the request grammar admits; the spans are the byte
/// ranges of closed outer blocks.
pub(crate) fn scan_tool_calls(text: &[u8], markers: &[&[u8]], partial: bool) -> DialectScan {
    let mut scan = DialectScan::default();
    let mut cursor = 0;
    let mut envelope_begin: Option<usize> = None;
    let mut envelope_end = Vec::new();
    while cursor < text.len() {
        let mut invoke_start: Option<usize> = None;
        let mut syntax = 0;
        for (index, open) in INVOKE_OPENS.iter().enumerate() {
            if let Some(position) = find(text, open.as_bytes(), cursor)
                && invoke_start.is_none_or(|start| position < start)
            {
                invoke_start = Some(position);
                syntax = index;
            }
        }
        // Examine envelope boundaries only outside the parameter/invocation
        // ranges consumed below: an outer closing tag can be argument data.
        match envelope_begin {
            None => {
                let mut opening: &[u8] = &[];
                let mut begin: Option<usize> = None;
                for marker in markers {
                    if let Some(position) = find(text, marker, cursor)
                        && begin.is_none_or(|begin| position < begin)
                    {
                        begin = Some(position);
                        opening = marker;
                    }
                }
                // Bare invocation examples outside an outer envelope are
                // prose.
                let Some(begin) = begin else {
                    break;
                };
                envelope_begin = Some(begin);
                let name = opening.iter().position(|&byte| byte == b'<').map_or(0, |at| at + 1);
                envelope_end = [b"</", &opening[name..]].concat();
                cursor = begin + opening.len();
                continue;
            }
            Some(begin) => {
                if let Some(end) = find(text, &envelope_end, cursor)
                    && invoke_start.is_none_or(|start| end < start)
                {
                    cursor = end + envelope_end.len();
                    scan.spans.push((begin, cursor));
                    envelope_begin = None;
                    continue;
                }
            }
        }
        let Some(invoke_start) = invoke_start else {
            break;
        };
        let Some(tag_end) = find(text, b">", invoke_start) else {
            break;
        };
        let parameter_close = PARAMETER_CLOSES[syntax].as_bytes();
        let mut call = ScannedCall {
            name: attribute(&text[invoke_start..=tag_end], "name").unwrap_or_default(),
            ..ScannedCall::default()
        };
        let mut valid = !call.name.is_empty();
        let mut protected_end = tag_end + 1;
        let mut parameter_cursor = tag_end + 1;
        while parameter_cursor < text.len() {
            let remainder = trim_ascii(&text[parameter_cursor..]);
            parameter_cursor = offset(text, remainder);
            if !remainder.starts_with(PARAMETER_OPENS[syntax].as_bytes()) {
                break;
            }
            let parameter_start = parameter_cursor;
            let parameter_tag_end = find(text, b">", parameter_start);
            let found_end =
                parameter_tag_end.and_then(|tag_end| find(text, parameter_close, tag_end));
            let (Some(parameter_tag_end), Some(mut parameter_end)) = (parameter_tag_end, found_end)
            else {
                if partial && let Some(parameter_tag_end) = parameter_tag_end {
                    let tag = &text[parameter_start..=parameter_tag_end];
                    if let Some(name) = attribute(tag, "name").filter(|name| !name.is_empty())
                        && attribute(tag, "string").is_none_or(|value| value == b"true")
                    {
                        call.unfinished = Some(ScannedArgument {
                            name,
                            value: before_partial_delimiter(
                                &text[parameter_tag_end + 1..],
                                parameter_close,
                            )
                            .to_vec(),
                            is_string: true,
                        });
                    }
                }
                protected_end = text.len();
                valid = false;
                break;
            };
            let tag = &text[parameter_start..=parameter_tag_end];
            let string_value = attribute(tag, "string");
            match attribute(tag, "name") {
                Some(parameter_name)
                    if !parameter_name.is_empty()
                        && string_value
                            .as_deref()
                            .is_none_or(|value| value == b"true" || value == b"false") =>
                {
                    let is_string = string_value.as_deref().is_none_or(|value| value == b"true");
                    // JSON strings may contain DSML delimiters. Find the end
                    // of the JSON value before interpreting the enclosing
                    // markup.
                    let mut end = Some(parameter_end);
                    while !is_string
                        && let Some(at) = end
                        && !is_json(trim_ascii(&text[parameter_tag_end + 1..at]))
                    {
                        end = find(text, parameter_close, at + parameter_close.len());
                    }
                    let Some(end) = end else {
                        protected_end = text.len();
                        valid = false;
                        break;
                    };
                    parameter_end = end;
                    let raw = &text[parameter_tag_end + 1..parameter_end];
                    let argument = ScannedArgument {
                        name: parameter_name,
                        value: if is_string { raw } else { trim_ascii(raw) }.to_vec(),
                        is_string,
                    };
                    // As for Qwen calls: drop an identical repeat and reject a
                    // conflicting one instead of letting the last value win.
                    match call.arguments.iter().find(|previous| previous.name == argument.name) {
                        None => call.arguments.push(argument),
                        Some(previous) => {
                            if previous.value != argument.value
                                || previous.is_string != argument.is_string
                            {
                                valid = false;
                            }
                        }
                    }
                }
                _ => valid = false,
            }
            parameter_cursor = parameter_end + parameter_close.len();
            protected_end = parameter_cursor;
        }
        let invoke_close = INVOKE_CLOSES[syntax].as_bytes();
        let complete = text[parameter_cursor..].starts_with(invoke_close);
        call.valid = valid;
        call.complete = complete;
        if (valid && complete) || (partial && !call.name.is_empty()) {
            scan.calls.push(call);
            if !(valid && complete) {
                break;
            }
        }
        cursor = if complete { parameter_cursor + invoke_close.len() } else { protected_end };
    }
    scan
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan(text: &str, partial: bool) -> DialectScan {
        let markers: Vec<&[u8]> = MARKERS.iter().map(|marker| marker.as_bytes()).collect();
        scan_tool_calls(text.as_bytes(), &markers, partial)
    }

    #[test]
    fn calls_and_blocks() {
        let block = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get\">\n\
                     <｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>\n\
                     <｜DSML｜parameter name=\"days\" string=\"false\"> 3 </｜DSML｜parameter>\n\
                     </｜DSML｜invoke>\n</｜DSML｜tool_calls>";
        let text = format!("answer{block} tail");
        let result = scan(&text, false);
        assert_eq!(result.calls.len(), 1);
        let call = &result.calls[0];
        assert!(call.valid && call.complete);
        assert_eq!(call.name, b"get");
        let arguments: Vec<_> = call
            .arguments
            .iter()
            .map(|argument| {
                (argument.name.as_slice(), argument.value.as_slice(), argument.is_string)
            })
            .collect();
        assert_eq!(arguments, [(&b"city"[..], &b"Paris"[..], true), (b"days", b"3", false)]);
        assert_eq!(result.spans, [("answer".len(), "answer".len() + block.len())]);
        // Bare invocations outside a block are prose.
        let bare = "<｜DSML｜invoke name=\"get\"></｜DSML｜invoke>";
        assert!(scan(bare, false).calls.is_empty());
    }

    #[test]
    fn json_values_may_hold_delimiters() {
        let text = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\n\
                    <｜DSML｜parameter name=\"o\" string=\"false\">{\"s\":\"</｜DSML｜parameter>\"}\
                    </｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
        let result = scan(text, false);
        assert_eq!(result.calls.len(), 1);
        assert_eq!(
            result.calls[0].arguments[0].value,
            r#"{"s":"</｜DSML｜parameter>"}"#.as_bytes()
        );
    }

    #[test]
    fn partial_calls() {
        let text = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"write\">\n\
                    <｜DSML｜parameter name=\"body\" string=\"true\">hello</｜DSML";
        let result = scan(text, true);
        assert_eq!(result.calls.len(), 1);
        let call = &result.calls[0];
        assert!(!call.complete && !call.valid);
        let unfinished = call.unfinished.as_ref().expect("unfinished");
        assert_eq!(unfinished.value, b"hello", "a partial closer is held back");
        assert!(scan(text, false).calls.is_empty(), "only a partial scan reports it");
        // Repeats must agree.
        let text = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\n\
                    <｜DSML｜parameter name=\"a\" string=\"true\">1</｜DSML｜parameter>\n\
                    <｜DSML｜parameter name=\"a\" string=\"true\">2</｜DSML｜parameter>\n\
                    </｜DSML｜invoke>\n</｜DSML｜tool_calls>";
        assert!(scan(text, false).calls.is_empty());
    }
}
