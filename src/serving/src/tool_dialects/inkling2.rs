//! Inkling 2 Mini's tool calls as its runner streams them: the dialect Gufo
//! 0.39.0's `src/models/inkling2/stream_dialect.hpp` registers
//! (`MakeStreamToolDialect`, `stream_dialect::Scan`), over the call parser
//! of the model's `text/tool_dialect.cpp` (`ScanToolCalls`,
//! `ParseAssistantOutput`) and its conversion in `text/gufo_adapter.hpp`.
//!
//! The model writes a turn as blocks, each closed by `<|end_message|>`:
//!
//! ```text
//! <|message_model|><|content_thinking|>REASONING<|end_message|>
//! <|message_model|><|content_text|>ANSWER<|end_message|>
//! <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
//! ```
//!
//! and ends with `<|content_model_end_sampling|>`. A grammar can name a
//! function only once, so the runner does not stream a call's block header
//! and first name: the call reaches the server as
//! `<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>`,
//! which [`ToolFormat::Inkling2`](gufo_core::json_constraint::ToolFormat)'s
//! syntax describes exactly. The dialect's scan rebuilds the canonical
//! block before each invoke token and reads it with the model's parser
//! ([`scan_blocks`]), then maps the spans back to the streamed text. Texts
//! are bytes, as the C++ `std::string_view`s, so a text may end inside a
//! character.

use gufo_generation_parse::config::{DialectScan, ScannedArgument, ScannedCall};

use super::find;

pub const HEADER: &str = "<|message_model|>";
pub const THINKING: &str = "<|content_thinking|>";
pub const CONTENT_TEXT: &str = "<|content_text|>";
pub const INVOKE_JSON: &str = "<|content_invoke_tool_json|>";
pub const END_MESSAGE: &str = "<|end_message|>";
pub const END_SAMPLING: &str = "<|content_model_end_sampling|>";

/// What the streamed call writes between the invoke token and its name
/// (`kNamePrefix`).
const NAME_PREFIX: &str = "{\"name\":\"";
/// The complete call header of the streamed dialect, the syntax's `open` +
/// `name_prefix` (`kReasoningHeader`).
const REASONING_HEADER: &str = "<|content_invoke_tool_json|>{\"name\":\"";

/// The dialect's single opener, the invoke token.
pub(crate) const MARKERS: [&str; 1] = [INVOKE_JSON];
/// A call header written inside a reasoning phase ends it (the runner's
/// `InitialOutputState`: a required call with reasoning off is generated in
/// a phase the model's own header and function name tokens, which have no
/// streamed text, fill).
pub(crate) const REASONING_MARKERS: [&str; 1] = [REASONING_HEADER];
pub(crate) const CLOSERS: [&str; 1] = [END_MESSAGE];

/// One argument of a call block as written (`dialect::Argument`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Argument {
    pub name: Vec<u8>,
    /// A string: the decoded text; otherwise the raw JSON text.
    pub value: Vec<u8>,
    pub is_string: bool,
}

/// One call block as written (`dialect::Call`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Call {
    pub name: Vec<u8>,
    pub arguments: Vec<Argument>,
    /// A string argument still open (partial scans).
    pub unfinished: Option<Argument>,
    pub valid: bool,
    pub complete: bool,
}

/// What [`scan_blocks`] found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Blocks {
    pub calls: Vec<Call>,
    /// `[begin, end)` of each complete call block, header through
    /// `<|end_message|>`.
    pub spans: Vec<(usize, usize)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum R {
    Ok,
    Incomplete,
    Bad,
}

fn starts_with_at(t: &[u8], p: usize, literal: &str) -> bool {
    t.get(p..).is_some_and(|rest| rest.starts_with(literal.as_bytes()))
}

/// Matches `literal` at `*p`; `Incomplete` when the text ends while still a
/// prefix of it (`Expect`).
fn expect(t: &[u8], p: &mut usize, literal: &[u8]) -> R {
    let available = &t[*p..];
    if available.len() >= literal.len() {
        if !available.starts_with(literal) {
            return R::Bad;
        }
        *p += literal.len();
        return R::Ok;
    }
    if literal.starts_with(available) { R::Incomplete } else { R::Bad }
}

/// Skips one JSON string starting at its opening quote (`SkipString`).
fn skip_string(t: &[u8], p: &mut usize) -> R {
    let mut i = *p + 1;
    while i < t.len() {
        let c = t[i];
        if c == b'"' {
            *p = i + 1;
            return R::Ok;
        }
        if c < 0x20 {
            return R::Bad;
        }
        if c == b'\\' {
            if i + 1 >= t.len() {
                return R::Incomplete;
            }
            if t[i + 1] == b'u' {
                if i + 6 > t.len() {
                    return R::Incomplete;
                }
                i += 6;
            } else {
                i += 2;
            }
        } else {
            i += 1;
        }
    }
    R::Incomplete
}

/// `SkipContainer`.
fn skip_container(t: &[u8], p: &mut usize, close: u8, depth: usize) -> R {
    if depth > 128 {
        return R::Bad;
    }
    let object = close == b'}';
    let mut i = *p + 1;
    let mut first = true;
    loop {
        if i >= t.len() {
            return R::Incomplete;
        }
        if t[i] == close {
            *p = i + 1;
            return R::Ok;
        }
        if !first {
            if t[i] != b',' {
                return R::Bad;
            }
            i += 1;
            if i >= t.len() {
                return R::Incomplete;
            }
        }
        first = false;
        if object {
            if t[i] != b'"' {
                return R::Bad;
            }
            let r = skip_string(t, &mut i);
            if r != R::Ok {
                return r;
            }
            if i >= t.len() {
                return R::Incomplete;
            }
            if t[i] != b':' {
                return R::Bad;
            }
            i += 1;
            if i >= t.len() {
                return R::Incomplete;
            }
        }
        let r = skip_value(t, &mut i, depth + 1);
        if r != R::Ok {
            return r;
        }
    }
}

/// Skips one compact JSON value (`SkipValue`).
fn skip_value(t: &[u8], p: &mut usize, depth: usize) -> R {
    let Some(&c) = t.get(*p) else {
        return R::Incomplete;
    };
    match c {
        b'"' => return skip_string(t, p),
        b'{' => return skip_container(t, p, b'}', depth),
        b'[' => return skip_container(t, p, b']', depth),
        b't' => return expect(t, p, b"true"),
        b'f' => return expect(t, p, b"false"),
        b'n' => return expect(t, p, b"null"),
        b'-' | b'0'..=b'9' => {}
        _ => return R::Bad,
    }
    let mut i = *p;
    while i < t.len() && matches!(t[i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
        i += 1;
    }
    if i >= t.len() {
        return R::Incomplete; // the number may continue
    }
    *p = i;
    R::Ok
}

/// Keeps the decoded text of a document that is one JSON string.
#[derive(Default)]
struct StringSink(Option<Vec<u8>>);

impl gufo_json::Sink for StringSink {
    fn event(&mut self, event: gufo_json::Event<'_>) -> Result<(), gufo_json::Stopped> {
        match event {
            gufo_json::Event::String(text) if self.0.is_none() => {
                self.0 = Some(text.to_vec());
                Ok(())
            }
            _ => Err(gufo_json::Stopped),
        }
    }
}

/// The text of a complete JSON string literal, which Gufo's parser reads
/// (`json::Parse` and `str()`); `None` when it rejects the literal (an
/// invalid escape, an unpaired surrogate, malformed UTF-8).
fn json_string(literal: &[u8]) -> Option<Vec<u8>> {
    let mut sink = StringSink::default();
    gufo_json::parse(literal, &mut sink).ok()?;
    sink.0
}

/// A JSON string literal as `json.dumps(s, ensure_ascii=False)` writes it,
/// byte by byte (the model's `json::QuoteString`): bytes of 0x80 and above
/// pass through, valid UTF-8 or not.
fn quote_bytes(s: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() + 2);
    out.push(b'"');
    for &c in s {
        match c {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            0x08 => out.extend_from_slice(b"\\b"),
            0x0c => out.extend_from_slice(b"\\f"),
            0..0x20 => out.extend_from_slice(format!("\\u{c:04x}").as_bytes()),
            _ => out.push(c),
        }
    }
    out.push(b'"');
    out
}

/// Decodes a possibly truncated JSON string body, holding back an
/// incomplete trailing escape (`DecodePartialString`). A `\u` escape decodes
/// on its own, so each half of a surrogate pair is dropped, as in C++.
fn decode_partial_string(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len());
    let mut i = 0;
    while i < body.len() {
        let c = body[i];
        if c != b'\\' {
            out.push(c);
            i += 1;
            continue;
        }
        let Some(&escape) = body.get(i + 1) else {
            break;
        };
        if escape == b'u' {
            if i + 6 > body.len() {
                break;
            }
            let mut quoted = Vec::with_capacity(8);
            quoted.push(b'"');
            quoted.extend_from_slice(&body[i..i + 6]);
            quoted.push(b'"');
            if let Some(decoded) = json_string(&quoted) {
                out.extend_from_slice(&decoded);
            }
            i += 6;
            continue;
        }
        out.push(match escape {
            b'n' => b'\n',
            b't' => b'\t',
            b'r' => b'\r',
            b'b' => 0x08,
            b'f' => 0x0c,
            other => other,
        });
        i += 2;
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CallResult {
    NotCall,
    /// Complete, ending at this offset.
    Complete(usize),
    Incomplete,
    Malformed,
}

fn incomplete_or_malformed(r: R) -> CallResult {
    if r == R::Incomplete { CallResult::Incomplete } else { CallResult::Malformed }
}

/// Parses one call block starting at the header at `p` (`ParseCall`).
fn parse_call(t: &[u8], p: usize, partial: bool, call: &mut Call) -> CallResult {
    let mut i = p + HEADER.len();
    // The header's name, up to the invoke token.
    let name_begin = i;
    while i < t.len() && t[i] != b'<' {
        i += 1;
    }
    if i >= t.len() {
        return CallResult::Incomplete; // still in the name
    }
    if i == name_begin && (starts_with_at(t, i, THINKING) || starts_with_at(t, i, CONTENT_TEXT)) {
        return CallResult::NotCall;
    }
    if i == name_begin && i + 1 < t.len() && t[i + 1] != b'|' {
        return CallResult::NotCall;
    }
    let name = &t[name_begin..i];
    if name.is_empty() {
        // "<|message_model|><|" and something else, or an incomplete
        // control token.
        let mut q = i;
        return if expect(t, &mut q, INVOKE_JSON.as_bytes()) == R::Incomplete {
            CallResult::Incomplete
        } else {
            CallResult::NotCall
        };
    }
    let quoted = quote_bytes(name);
    for literal in [INVOKE_JSON.as_bytes(), b"{\"name\":", &quoted, b",\"args\":"] {
        let r = expect(t, &mut i, literal);
        if r != R::Ok {
            return incomplete_or_malformed(r);
        }
    }
    call.name = name.to_vec();
    // The args object.
    let Some(&open) = t.get(i) else {
        return CallResult::Incomplete;
    };
    if open != b'{' {
        return CallResult::Malformed;
    }
    i += 1;
    let mut first = true;
    loop {
        let Some(&c) = t.get(i) else {
            return CallResult::Incomplete;
        };
        if c == b'}' {
            i += 1;
            break;
        }
        if !first {
            if c != b',' {
                return CallResult::Malformed;
            }
            i += 1;
            if i >= t.len() {
                return CallResult::Incomplete;
            }
        }
        first = false;
        if t[i] != b'"' {
            return CallResult::Malformed;
        }
        let key_begin = i;
        let r = skip_string(t, &mut i);
        if r != R::Ok {
            return incomplete_or_malformed(r);
        }
        let Some(key) = json_string(&t[key_begin..i]) else {
            return CallResult::Malformed;
        };
        let Some(&colon) = t.get(i) else {
            return CallResult::Incomplete;
        };
        if colon != b':' {
            return CallResult::Malformed;
        }
        i += 1;
        if i >= t.len() {
            return CallResult::Incomplete;
        }
        let value_begin = i;
        match skip_value(t, &mut i, 0) {
            R::Bad => return CallResult::Malformed,
            R::Incomplete => {
                if partial && t[value_begin] == b'"' {
                    call.unfinished = Some(Argument {
                        name: key,
                        value: decode_partial_string(&t[value_begin + 1..]),
                        is_string: true,
                    });
                }
                return CallResult::Incomplete;
            }
            R::Ok => {}
        }
        let raw = &t[value_begin..i];
        let argument = if raw[0] == b'"' {
            let Some(value) = json_string(raw) else {
                return CallResult::Malformed;
            };
            Argument { name: key, value, is_string: true }
        } else {
            Argument { name: key, value: raw.to_vec(), is_string: false }
        };
        call.arguments.push(argument);
    }
    match t.get(i) {
        None => return CallResult::Incomplete,
        Some(b'}') => i += 1,
        Some(_) => return CallResult::Malformed,
    }
    let r = expect(t, &mut i, END_MESSAGE.as_bytes());
    if r != R::Ok {
        return incomplete_or_malformed(r);
    }
    call.complete = true;
    call.valid = true;
    CallResult::Complete(i)
}

/// Every call block of `text`, the model's own output from its first block
/// header, and the span of each complete one (the model's
/// `dialect::ScanToolCalls`). With `partial`, the text may end inside a
/// call: the one unfinished call later text could still complete comes
/// last, with `complete == false`.
pub fn scan_blocks(text: &[u8], partial: bool) -> Blocks {
    let mut blocks = Blocks::default();
    let mut p = find(text, HEADER.as_bytes(), 0);
    while let Some(at) = p.filter(|&at| at < text.len()) {
        let mut call = Call::default();
        match parse_call(text, at, partial, &mut call) {
            CallResult::Complete(end) => {
                blocks.calls.push(call);
                blocks.spans.push((at, end));
                p = find(text, HEADER.as_bytes(), end);
            }
            CallResult::Incomplete => {
                if partial && !call.name.is_empty() {
                    call.complete = false;
                    call.valid = true;
                    blocks.calls.push(call);
                }
                break;
            }
            // A thinking or text block: skip to its end.
            CallResult::NotCall => {
                let Some(end) = find(text, END_MESSAGE.as_bytes(), at + HEADER.len()) else {
                    break;
                };
                p = find(text, HEADER.as_bytes(), end + END_MESSAGE.len());
            }
            // Malformed: the header is text; move on.
            CallResult::Malformed => p = find(text, HEADER.as_bytes(), at + HEADER.len()),
        }
    }
    blocks
}

/// A call [`parse_assistant_output`] read (`ParsedOutput::ToolCall`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub name: Vec<u8>,
    /// The args object exactly as written.
    pub arguments_json: Vec<u8>,
}

/// A complete model output split into its blocks (`ParsedOutput`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedOutput {
    pub reasoning: Vec<u8>,
    pub content: Vec<u8>,
    pub tool_calls: Vec<ParsedToolCall>,
    /// The text ended inside a block.
    pub truncated: bool,
}

/// `piece` up to the first `<|content_model_end_sampling|>`.
fn before_end_sampling(piece: &[u8]) -> &[u8] {
    match find(piece, END_SAMPLING.as_bytes(), 0) {
        Some(at) => &piece[..at],
        None => piece,
    }
}

/// Splits a complete model output (control tokens as text) into
/// reasoning, content and tool calls; the trailing
/// `<|content_model_end_sampling|>` is optional (`ParseAssistantOutput`).
pub fn parse_assistant_output(text: &[u8]) -> ParsedOutput {
    let mut out = ParsedOutput::default();
    let mut p = 0;
    while p < text.len() {
        if starts_with_at(text, p, END_SAMPLING) {
            break;
        }
        if !starts_with_at(text, p, HEADER) {
            // Stray text outside any block is content.
            let stop = find(text, HEADER.as_bytes(), p).unwrap_or(text.len());
            out.content.extend_from_slice(before_end_sampling(&text[p..stop]));
            p = stop;
            continue;
        }
        let body = p + HEADER.len();
        let think = starts_with_at(text, body, THINKING);
        if think || starts_with_at(text, body, CONTENT_TEXT) {
            let start = body + if think { THINKING.len() } else { CONTENT_TEXT.len() };
            let piece = match find(text, END_MESSAGE.as_bytes(), start) {
                None => {
                    out.truncated = true;
                    p = text.len();
                    before_end_sampling(&text[start..])
                }
                Some(end) => {
                    p = end + END_MESSAGE.len();
                    &text[start..end]
                }
            };
            let target = if think { &mut out.reasoning } else { &mut out.content };
            target.extend_from_slice(piece);
            continue;
        }
        let blocks = scan_blocks(&text[p..], false);
        if let (Some(&(0, end)), Some(call)) = (blocks.spans.first(), blocks.calls.first()) {
            let block = &text[p..p + end];
            // The arguments exactly as written: between "args": and the
            // closing "}" and end.
            const ARGS: &[u8] = b",\"args\":";
            let invoke = find(block, INVOKE_JSON.as_bytes(), 0).unwrap_or(0);
            let arguments = find(block, ARGS, invoke).unwrap_or(0) + ARGS.len();
            out.tool_calls.push(ParsedToolCall {
                name: call.name.clone(),
                arguments_json: block[arguments..block.len() - END_MESSAGE.len() - 1].to_vec(),
            });
            p += end;
            continue;
        }
        // An unparsable block: keep it as content so nothing is lost.
        out.truncated = true;
        out.content.extend_from_slice(&text[p..]);
        p = text.len();
    }
    out
}

/// Where the JSON string whose opening quote precedes `from` ends, just
/// past its closing quote; `None` when the text ends first (`NameEnd`).
fn name_end(text: &[u8], from: usize) -> Option<usize> {
    let mut i = from;
    while i < text.len() {
        if text[i] == b'\\' {
            i += 1;
        } else if text[i] == b'"' {
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

/// A block header put back before an invoke token of the streamed text.
struct Insertion {
    /// Where it begins in the canonical text.
    canonical_at: usize,
    /// The invoke token's offset in the streamed text.
    streamed_at: usize,
    len: usize,
}

/// `ScannedToolCall`s of the model's calls (`gufo_adapter::ScanToolCalls`).
fn scanned(call: Call) -> ScannedCall {
    let argument = |argument: Argument| ScannedArgument {
        name: argument.name,
        value: argument.value,
        is_string: argument.is_string,
    };
    ScannedCall {
        name: call.name,
        arguments: call.arguments.into_iter().map(argument).collect(),
        unfinished: call
            .unfinished
            .map(|unfinished| ScannedArgument { is_string: true, ..argument(unfinished) }),
        valid: call.valid,
        complete: call.complete,
    }
}

/// The calls of the streamed `text`, which starts at the first invoke
/// token, with the span of each complete call (`stream_dialect::Scan`):
/// `<|message_model|>NAME` goes back before each invoke token whose name
/// has been written, the model's parser reads that canonical text, and a
/// span edge inside a header put back maps to its invoke token. With
/// `partial`, the one unfinished call later text could complete comes
/// last. The markers are the dialect's own.
pub(crate) fn scan_tool_calls(text: &[u8], _markers: &[&[u8]], partial: bool) -> DialectScan {
    let mut canonical = Vec::with_capacity(text.len());
    let mut insertions = Vec::new();
    let mut at = 0;
    while let Some(invoke) = find(text, INVOKE_JSON.as_bytes(), at) {
        canonical.extend_from_slice(&text[at..invoke]);
        let name_at = invoke + INVOKE_JSON.len();
        let mut header = Vec::new();
        if text[name_at..].starts_with(NAME_PREFIX.as_bytes()) {
            let start = name_at + NAME_PREFIX.len();
            if let Some(end) = name_end(text, start) {
                header.extend_from_slice(HEADER.as_bytes());
                header.extend_from_slice(&text[start..end - 1]);
            }
        }
        insertions.push(Insertion {
            canonical_at: canonical.len(),
            streamed_at: invoke,
            len: header.len(),
        });
        canonical.extend_from_slice(&header);
        canonical.extend_from_slice(INVOKE_JSON.as_bytes());
        at = name_at;
    }
    canonical.extend_from_slice(&text[at..]);
    let blocks = scan_blocks(&canonical, partial);
    let back = |position: usize| {
        let mut removed = 0;
        for insertion in &insertions {
            if position >= insertion.canonical_at + insertion.len {
                removed += insertion.len;
            } else if position >= insertion.canonical_at {
                return insertion.streamed_at;
            }
        }
        position - removed
    };
    DialectScan {
        calls: blocks.calls.into_iter().map(scanned).collect(),
        spans: blocks.spans.into_iter().map(|(begin, end)| (back(begin), back(end))).collect(),
    }
}

/// The block parser's cases of the model's `tests/text/text_tests.cpp`
/// (`TestDialect`), on the text its chat template renders, and the scan of
/// the streamed calls: whole, every prefix, bytewise growth and the spans
/// mapped back.
#[cfg(test)]
mod tests {
    use super::*;

    /// A call block as the model writes it.
    fn block(name: &str, arguments: &str) -> String {
        format!(
            "{HEADER}{name}{INVOKE_JSON}{{\"name\":\"{name}\",\"args\":{arguments}}}{END_MESSAGE}"
        )
    }

    /// The same call as the runner streams it.
    fn streamed(name: &str, arguments: &str) -> String {
        format!("{INVOKE_JSON}{{\"name\":\"{name}\",\"args\":{arguments}}}{END_MESSAGE}")
    }

    fn argument(name: &str, value: &str, is_string: bool) -> ScannedArgument {
        ScannedArgument { name: name.into(), value: value.into(), is_string }
    }

    /// `renderer_output_reads_back`: an assistant turn of the chat template
    /// (a thought, two calls with sorted top-level keys) reads back.
    #[test]
    fn rendered_turn_reads_back() {
        let turn = format!(
            "{HEADER}{THINKING}think{END_MESSAGE}{}{}",
            block(
                "get_weather",
                r#"{"city":"Par\"is","n":[1,2.5],"o":{"b":1,"a":null},"unit":"c"}"#
            ),
            block("noargs", "{}"),
        );
        let parsed = parse_assistant_output(turn.as_bytes());
        assert_eq!(parsed.reasoning, b"think");
        let names: Vec<&[u8]> = parsed.tool_calls.iter().map(|c| c.name.as_slice()).collect();
        assert_eq!(names, [&b"get_weather"[..], b"noargs"]);
        assert_eq!(
            String::from_utf8_lossy(&parsed.tool_calls[0].arguments_json),
            r#"{"city":"Par\"is","n":[1,2.5],"o":{"b":1,"a":null},"unit":"c"}"#
        );
        assert_eq!(parsed.tool_calls[1].arguments_json, b"{}", "empty args");
        let blocks = scan_blocks(turn.as_bytes(), false);
        assert!(blocks.calls.len() == 2 && blocks.spans.len() == 2, "scan");
        assert!(blocks.calls[0].valid && blocks.calls[0].complete, "scan");
        let arguments = &blocks.calls[0].arguments;
        assert_eq!(arguments.len(), 4);
        assert!(
            arguments[0].name == b"city"
                && arguments[0].value == b"Par\"is"
                && arguments[0].is_string
        );
        assert!(
            arguments[1].name == b"n"
                && arguments[1].value == b"[1,2.5]"
                && !arguments[1].is_string
        );
    }

    #[test]
    fn blocks_thinking_text_and_calls() {
        let out = format!(
            "{HEADER}{THINKING}let me see{END_MESSAGE}{HEADER}{CONTENT_TEXT}Checking.{END_MESSAGE}{}\
             {END_SAMPLING}",
            block("f", r#"{"a":"x"}"#)
        );
        let parsed = parse_assistant_output(out.as_bytes());
        assert_eq!(parsed.reasoning, b"let me see");
        assert_eq!(parsed.content, b"Checking.");
        assert!(parsed.tool_calls.len() == 1 && !parsed.truncated, "blocks");
        let blocks = scan_blocks(out.as_bytes(), false);
        assert!(
            blocks.calls.len() == 1 && blocks.calls[0].name == b"f" && blocks.spans.len() == 1,
            "the scan skips other blocks"
        );
        let (begin, end) = blocks.spans[0];
        assert_eq!(&out.as_bytes()[begin..end], block("f", r#"{"a":"x"}"#).as_bytes());
    }

    #[test]
    fn partial_blocks_grow_monotonically() {
        let call = block("w", r#"{"city":"Par\u00e9s\n!","k":12}"#);
        let call = call.as_bytes();
        let mut last = Vec::new();
        for n in 1..call.len() {
            let blocks = scan_blocks(&call[..n], true);
            assert!(blocks.spans.is_empty(), "no span before the end (n={n})");
            if let Some(unfinished) = blocks.calls.last().and_then(|c| c.unfinished.as_ref()) {
                assert!(unfinished.value.starts_with(&last), "the string only grows (n={n})");
                last.clone_from(&unfinished.value);
            }
        }
        assert_eq!(last, "Parés\n!".as_bytes());
        let blocks = scan_blocks(call, true);
        assert!(blocks.calls.len() == 1 && blocks.calls[0].complete && blocks.spans.len() == 1);
    }

    #[test]
    fn malformed_blocks_are_not_calls() {
        let mismatch =
            format!("{HEADER}f{INVOKE_JSON}{{\"name\":\"g\",\"args\":{{}}}}{END_MESSAGE}");
        let blocks = scan_blocks(mismatch.as_bytes(), false);
        assert!(blocks.calls.is_empty() && blocks.spans.is_empty(), "a name mismatch");
        let bad = block("f", r#"{"a":}"#);
        assert!(scan_blocks(bad.as_bytes(), false).calls.is_empty(), "bad JSON");
        let spaced =
            format!("{HEADER}f{INVOKE_JSON}{{\"name\": \"f\",\"args\":{{}}}}{END_MESSAGE}");
        assert!(scan_blocks(spaced.as_bytes(), false).calls.is_empty(), "the JSON is compact");
    }

    #[test]
    fn a_streamed_call_reads_with_its_span() {
        let text = streamed("get_weather", r#"{"city":"Paris","days":3,"o":{"k":[1]}}"#);
        let scan = scan_tool_calls(text.as_bytes(), &[], false);
        assert_eq!(
            scan.calls,
            [ScannedCall {
                name: b"get_weather".to_vec(),
                arguments: vec![
                    argument("city", "Paris", true),
                    argument("days", "3", false),
                    argument("o", r#"{"k":[1]}"#, false),
                ],
                unfinished: None,
                valid: true,
                complete: true,
            }]
        );
        assert_eq!(scan.spans, [(0, text.len())], "the span is the streamed call");
    }

    /// Spans map back to the streamed text: a call's begins at its invoke
    /// token, its end after its `<|end_message|>`, around text and calls
    /// whose names are no headers.
    #[test]
    fn spans_map_back_to_the_streamed_text() {
        let first = streamed("f", "{}");
        let second = streamed("g", r#"{"k":true}"#);
        let text = format!("{first}\n{second} Done.");
        let scan = scan_tool_calls(text.as_bytes(), &[], false);
        let names: Vec<&[u8]> = scan.calls.iter().map(|c| c.name.as_slice()).collect();
        assert_eq!(names, [&b"f"[..], b"g"]);
        let second_at = first.len() + 1;
        assert_eq!(scan.spans, [(0, first.len()), (second_at, second_at + second.len())]);
        assert_eq!(&text.as_bytes()[scan.spans[1].0..scan.spans[1].1], second.as_bytes());

        // A malformed call keeps its text; the next one still maps back.
        let broken = format!("{INVOKE_JSON}{{\"name\":\"f\",\"args\":{{\"a\":}}}}{END_MESSAGE}");
        let text = format!("{broken}{second}");
        let scan = scan_tool_calls(text.as_bytes(), &[], false);
        assert_eq!(scan.calls.len(), 1);
        assert_eq!(scan.spans, [(broken.len(), text.len())]);
    }

    /// Every prefix of a streamed call, as streaming feeds it: nothing before
    /// the header up to `"args":` is written, then a call whose closed
    /// arguments and open string only grow, and its span once
    /// `<|end_message|>` is complete.
    #[test]
    fn a_streamed_call_grows_bytewise() {
        let call = streamed("w", r#"{"city":"Par\u00e9s\n!","k":12,"z":"end"}"#);
        let call = call.as_bytes();
        let header = INVOKE_JSON.len() + r#"{"name":"w","args":"#.len();
        let mut last_value = Vec::new();
        let mut last_arguments = 0;
        for n in 0..call.len() {
            let scan = scan_tool_calls(&call[..n], &[], true);
            assert!(scan.spans.is_empty(), "no span before the end (n={n})");
            if n < header {
                assert!(scan.calls.is_empty(), "no call before its header (n={n})");
                continue;
            }
            assert!(scan.calls.len() == 1, "one unfinished call (n={n})");
            let found = &scan.calls[0];
            assert!(found.name == b"w" && found.valid && !found.complete, "n={n}");
            assert!(found.arguments.len() >= last_arguments, "arguments only grow (n={n})");
            last_arguments = found.arguments.len();
            if let Some(unfinished) = &found.unfinished {
                assert!(unfinished.is_string, "n={n}");
                if unfinished.name == b"city" {
                    assert!(unfinished.value.starts_with(&last_value), "n={n}");
                    last_value.clone_from(&unfinished.value);
                }
            }
        }
        assert_eq!(last_value, "Parés\n!".as_bytes());
        assert_eq!(last_arguments, 3, "the arguments close before the call");
        let scan = scan_tool_calls(call, &[], true);
        assert!(
            scan.calls.len() == 1 && scan.calls[0].complete && scan.calls[0].unfinished.is_none()
        );
        assert_eq!(scan.calls[0].arguments.len(), 3);
        assert_eq!(scan.spans, [(0, call.len())]);
    }

    /// A complete call, then one still streaming: the first keeps its span,
    /// the second comes last without one.
    #[test]
    fn a_partial_call_follows_complete_ones() {
        let first = streamed("f", r#"{"a":1}"#);
        let text = format!("{first}{INVOKE_JSON}{{\"name\":\"g\",\"args\":{{\"s\":\"hel");
        let scan = scan_tool_calls(text.as_bytes(), &[], true);
        assert_eq!(scan.spans, [(0, first.len())]);
        assert_eq!(scan.calls.len(), 2);
        assert!(scan.calls[0].complete);
        assert!(!scan.calls[1].complete && scan.calls[1].name == b"g");
        assert_eq!(scan.calls[1].unfinished, Some(argument("s", "hel", true)));
        let whole = scan_tool_calls(text.as_bytes(), &[], false);
        assert_eq!(whole.calls.len(), 1, "a final scan drops the unfinished call");
    }

    /// The name goes back into the header as written: an escaped name does
    /// not match its quoted spelling, so it is no call, as in C++ (the
    /// grammar's name delimiters keep `"` and `\` out of constrained names).
    #[test]
    fn an_escaped_name_is_no_call() {
        let text = format!("{INVOKE_JSON}{{\"name\":\"a\\\"b\",\"args\":{{}}}}{END_MESSAGE}");
        let scan = scan_tool_calls(text.as_bytes(), &[], false);
        assert!(scan.calls.is_empty() && scan.spans.is_empty());
        // Neither is an invoke token without a name prefix.
        let text = format!("{INVOKE_JSON}{{\"args\":{{}},\"name\":\"f\"}}{END_MESSAGE}");
        assert_eq!(scan_tool_calls(text.as_bytes(), &[], true), DialectScan::default());
    }

    #[test]
    fn markers() {
        let syntax = gufo_core::json_constraint::ToolFormat::Inkling2.syntax().expect("syntax");
        assert_eq!(MARKERS, [syntax.open.as_str()], "the syntax opens at the marker");
        assert_eq!(REASONING_MARKERS, [format!("{}{}", syntax.open, syntax.name_prefix)]);
        assert_eq!(NAME_PREFIX, syntax.name_prefix);
        assert_eq!(format!("}}{}", CLOSERS[0]), syntax.close);
    }
}
