//! Tool calls in a Loom package's own syntax, read and written here
//! (`loom_tool_scan.hpp`).
//!
//! A package whose calls the server can parse streams them as the model
//! writes them: the runner hands the raw call text to the server, which
//! reads it with the dialect the runner names
//! ([`TextModelRunner::tool_dialect`](gufo_core::text::TextModelRunner::tool_dialect)).
//! Qwen XML and Hermes are built into the server; the other formats with
//! JSON-shaped arguments (`dialect`: a call written as `open name_prefix NAME
//! name_suffix ARGUMENTS close`, ARGUMENTS the parameter object in the
//! syntax's [`ValueSyntax`]) have a dialect here ([`SCANNED_FORMATS`]),
//! parsed by [`scan_calls`]. [`write_calls`] spells the package reader's
//! parsed calls in the same syntax, for calls that did not stream raw.

use std::sync::OnceLock;

use gufo_core::json::{self, Value};
use gufo_core::json_constraint::{ToolSyntax, ValueSyntax};
use gufo_core::text::{DialectScan, ScannedArgument, ScannedCall, ToolDialect};

use crate::dialect::native_dialect_of;

/// A package call format the server parses through a dialect of this
/// crate, by `call_format`: its calls stream as the model writes them. The
/// marker opening a call is the syntax's own. Where that opener also starts
/// other output (every Inkling 2 message starts with `<|message_model|>`),
/// `trigger` is the later part of the call header that only a call writes;
/// the raw text still starts at the call's opener (`ScannedFormat`).
#[derive(Debug, PartialEq, Eq)]
pub struct ScannedFormat {
    pub call_format: &'static str,
    /// The dialect's identity (`ToolDialect::id`).
    pub id: &'static str,
    pub trigger: &'static str,
}

/// The scanned formats (`kScannedFormats`).
pub const SCANNED_FORMATS: [ScannedFormat; 2] = [
    ScannedFormat { call_format: "gemma4", id: "loom-gemma4", trigger: "" },
    ScannedFormat {
        call_format: "inkling2",
        id: "loom-inkling2",
        trigger: "<|content_invoke_tool_json|>",
    },
];

/// The dialect of a scanned format: its syntax, whose spelling does not
/// depend on the rest of the package's chat configuration, and the opener
/// that starts its calls.
#[derive(Debug)]
pub struct ScannedDialect {
    pub format: &'static ScannedFormat,
    syntax: ToolSyntax,
    markers: &'static [&'static str],
}

impl ScannedDialect {
    /// The dialect of `call_format`, when it is a scanned format; built once
    /// per process, as Gufo registers them at load (`FindScannedFormat`,
    /// `ScannedSyntax`).
    pub fn of(call_format: &str) -> Option<&'static Self> {
        static DIALECTS: OnceLock<Vec<ScannedDialect>> = OnceLock::new();
        let dialects = DIALECTS.get_or_init(|| {
            SCANNED_FORMATS
                .iter()
                .map(|format| {
                    let chat = Value::object().with("call_format", format.call_format);
                    let syntax = native_dialect_of(&chat)
                        .tools
                        .expect("every scanned format has a native call syntax");
                    // The server finds calls by the syntax's opener. The
                    // strings live as long as the dialects: for the process.
                    let open: &'static str = Box::leak(syntax.open.clone().into_boxed_str());
                    ScannedDialect { format, syntax, markers: Box::leak(Box::new([open])) }
                })
                .collect()
        });
        dialects.iter().find(|dialect| dialect.format.call_format == call_format)
    }

    pub fn syntax(&self) -> &ToolSyntax {
        &self.syntax
    }
}

impl ToolDialect for ScannedDialect {
    fn id(&self) -> &str {
        self.format.id
    }

    fn markers(&self) -> &'static [&'static str] {
        self.markers
    }

    fn syntax(&self) -> &ToolSyntax {
        &self.syntax
    }

    fn scan(&self, text: &[u8], markers: &[&[u8]], partial: bool) -> DialectScan {
        scan_calls(&self.syntax, text, markers, partial)
    }
}

/// Where a value read stopped: complete, at the end of the text (it may
/// still be completed), or at text it cannot be (malformed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Read {
    Done,
    End,
    Bad,
}

/// `std::isspace` in the C locale.
fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\x0b' | b'\x0c' | b'\r')
}

/// The first `needle` in `haystack` at or after `from`.
fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    let tail = haystack.get(from..)?;
    if needle.is_empty() {
        return Some(from);
    }
    tail.windows(needle.len()).position(|window| window == needle).map(|at| at + from)
}

/// The byte count of `delimiter`'s longest prefix that `text` ends with
/// (`PartialSuffix`).
fn partial_suffix(text: &[u8], delimiter: &[u8]) -> usize {
    (1..=text.len().min(delimiter.len().saturating_sub(1)))
        .rev()
        .find(|&size| delimiter.starts_with(&text[text.len() - size..]))
        .unwrap_or(0)
}

fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Reads values in a syntax's spelling into JSON (`ValueReader`). Strings
/// are raw text between the syntax's delimiters (or JSON strings, which a
/// model may also write); keys are bare, quoted or delimited. A read
/// advances `at` past what it read. When a read ends with the text inside a
/// string, `open` holds its text so far (without a possible partial closing
/// delimiter).
struct ValueReader<'a> {
    text: &'a [u8],
    values: &'a ValueSyntax,
}

impl ValueReader<'_> {
    fn value(&self, at: &mut usize, out: &mut Value, open: Option<&mut String>) -> Read {
        self.space(at);
        let Some(&c) = self.text.get(*at) else {
            return Read::End;
        };
        if c == b'{' {
            return self.object(at, out);
        }
        if c == b'[' {
            return self.array(at, out);
        }
        if self.delimited() && self.starts(*at, &self.values.string_open) {
            let mut text = String::new();
            let read = self.delimited_string(at, &mut text, open);
            if read == Read::Done {
                *out = Value::from(text);
            }
            return read;
        }
        if c == b'"' || (self.starts(*at, "'") && self.values.keyword_root) {
            let mut text = String::new();
            let read = self.quoted_string(at, &mut text, open);
            if read == Read::Done {
                *out = Value::from(text);
            }
            return read;
        }
        self.scalar(at, out)
    }

    /// Members of an object whose `{` is at `at`, reporting each one
    /// complete to `member(key, value)` as it is read. With `open`, a
    /// string member still being written leaves its key and text there.
    fn members(
        &self,
        at: &mut usize,
        mut member: impl FnMut(String, Value),
        mut open: Option<(&mut String, &mut String)>,
    ) -> Read {
        match self.text.get(*at) {
            None => return Read::End,
            Some(&c) if c != b'{' => return Read::Bad,
            Some(_) => *at += 1,
        }
        let mut first = true;
        loop {
            self.space(at);
            let Some(&c) = self.text.get(*at) else {
                return Read::End;
            };
            if c == b'}' {
                *at += 1;
                return Read::Done;
            }
            if !first {
                if c != b',' {
                    return Read::Bad;
                }
                *at += 1;
                self.space(at);
            }
            first = false;
            let mut key = String::new();
            let read = self.key(at, &mut key);
            if read != Read::Done {
                return read;
            }
            self.space(at);
            match self.text.get(*at) {
                None => return Read::End,
                Some(&c) if c != b':' => return Read::Bad,
                Some(_) => *at += 1,
            }
            let mut value = Value::Null;
            let mut partial = String::new();
            let read = self.value(at, &mut value, Some(&mut partial));
            if read == Read::End
                && !partial.is_empty()
                && let Some((open_key, open_value)) = open.as_mut()
            {
                **open_key = key.clone();
                **open_value = std::mem::take(&mut partial);
            }
            if read != Read::Done {
                return read;
            }
            member(key, value);
        }
    }

    fn space(&self, at: &mut usize) {
        while self.text.get(*at).is_some_and(|&c| is_space(c)) {
            *at += 1;
        }
    }

    fn delimited(&self) -> bool {
        !self.values.string_open.is_empty() && !self.values.string_close.is_empty()
    }

    fn starts(&self, at: usize, prefix: &str) -> bool {
        self.text.get(at..).is_some_and(|rest| rest.starts_with(prefix.as_bytes()))
    }

    fn object(&self, at: &mut usize, out: &mut Value) -> Read {
        let mut object = Value::object();
        let read = self.members(at, |key, value| object.set(&key, value), None);
        if read == Read::Done {
            *out = object;
        }
        read
    }

    fn array(&self, at: &mut usize, out: &mut Value) -> Read {
        let mut array = Value::array();
        *at += 1;
        let mut first = true;
        loop {
            self.space(at);
            let Some(&c) = self.text.get(*at) else {
                return Read::End;
            };
            if c == b']' {
                *at += 1;
                *out = array;
                return Read::Done;
            }
            if !first {
                if c != b',' {
                    return Read::Bad;
                }
                *at += 1;
            }
            first = false;
            let mut value = Value::Null;
            let read = self.value(at, &mut value, None);
            if read != Read::Done {
                return read;
            }
            array.push(value);
        }
    }

    fn key(&self, at: &mut usize, key: &mut String) -> Read {
        let Some(&c) = self.text.get(*at) else {
            return Read::End;
        };
        if self.delimited() && self.starts(*at, &self.values.string_open) {
            return self.delimited_string(at, key, None);
        }
        if c == b'"' {
            return self.quoted_string(at, key, None);
        }
        if !self.values.bare_keys {
            return Read::Bad;
        }
        // A bare key ends at ':'; it holds none of :{}[], and no space.
        let begin = *at;
        while let Some(&c) = self.text.get(*at).filter(|&&c| c != b':') {
            if b"{}[],".contains(&c) || is_space(c) {
                return if *at == begin { Read::Bad } else { Read::Done };
            }
            *at += 1;
        }
        if *at >= self.text.len() {
            return Read::End;
        }
        if *at == begin {
            return Read::Bad;
        }
        *key = lossy(&self.text[begin..*at]);
        Read::Done
    }

    fn delimited_string(
        &self,
        at: &mut usize,
        out: &mut String,
        open: Option<&mut String>,
    ) -> Read {
        let close = self.values.string_close.as_bytes();
        let begin = *at + self.values.string_open.len();
        let Some(end) = find(self.text, close, begin) else {
            if let Some(open) = open {
                let partial = &self.text[begin.min(self.text.len())..];
                *open = lossy(&partial[..partial.len() - partial_suffix(partial, close)]);
            }
            *at = self.text.len();
            return Read::End;
        };
        *out = lossy(&self.text[begin..end]);
        *at = end + close.len();
        Read::Done
    }

    /// A JSON string (or, in keyword arguments, Python's single-quoted
    /// one).
    fn quoted_string(&self, at: &mut usize, out: &mut String, open: Option<&mut String>) -> Read {
        let quote = self.text[*at];
        let mut i = *at + 1;
        while i < self.text.len() && self.text[i] != quote {
            i += if self.text[i] == b'\\' { 2 } else { 1 };
        }
        if i >= self.text.len() {
            if let Some(open) = open {
                // Only what decodes on its own: an escape near the end
                // (\uXXXX is the longest) may still be incomplete.
                let mut raw = &self.text[*at + 1..];
                if let Some(escape) = raw.iter().rposition(|&c| c == b'\\')
                    && escape + 6 > raw.len()
                {
                    raw = &raw[..escape];
                }
                let mut json = Vec::with_capacity(raw.len() + 2);
                json.push(b'"');
                json.extend_from_slice(raw);
                json.push(b'"');
                *open = json::parse(&json).map(|value| value.str().to_owned()).unwrap_or_default();
            }
            *at = self.text.len();
            return Read::End;
        }
        let mut json = self.text[*at..=i].to_vec();
        if quote == b'\'' {
            json[0] = b'"';
            *json.last_mut().expect("a quoted string") = b'"';
        }
        let Ok(value) = json::parse(&json) else {
            return Read::Bad;
        };
        *out = value.str().to_owned();
        *at = i + 1;
        Read::Done
    }

    /// A number, true, false or null (Python's True, False and None in
    /// keyword arguments). It ends where the next value separator starts.
    fn scalar(&self, at: &mut usize, out: &mut Value) -> Read {
        let begin = *at;
        while let Some(&c) = self.text.get(*at) {
            if b",}])".contains(&c)
                || is_space(c)
                || (self.delimited() && self.starts(*at, &self.values.string_open))
            {
                break;
            }
            *at += 1;
        }
        if *at >= self.text.len() {
            return Read::End;
        }
        let mut word = &self.text[begin..*at];
        if self.values.keyword_root {
            word = match word {
                b"True" => b"true",
                b"False" => b"false",
                b"None" => b"null",
                other => other,
            };
        }
        if word.is_empty() {
            return Read::Bad;
        }
        let Ok(value) = json::parse(word) else {
            return Read::Bad;
        };
        *out = value;
        if out.is_object() || out.is_array() || out.is_string() { Read::Bad } else { Read::Done }
    }
}

/// One top-level argument: strings keep their text, other values are JSON
/// (`Argument`).
fn argument(key: String, value: Value) -> ScannedArgument {
    if value.is_string() {
        return ScannedArgument {
            name: key.into_bytes(),
            value: value.str().as_bytes().to_vec(),
            is_string: true,
        };
    }
    ScannedArgument {
        name: key.into_bytes(),
        value: value.dump().unwrap_or_default().into_bytes(),
        is_string: false,
    }
}

/// `expect`: `part` at `at`, which then moves past it; `End` when the text
/// ends inside it.
fn expect(text: &[u8], at: &mut usize, part: &[u8]) -> Read {
    let rest = &text[*at..];
    if rest.starts_with(part) {
        *at += part.len();
        Read::Done
    } else if part.starts_with(rest) {
        Read::End
    } else {
        Read::Bad
    }
}

/// Reads every call of `syntax` (JSON-shaped arguments) in `text`, which
/// starts at the first of `markers`: the server's dialect scanner contract
/// (`ScanCalls`). Text between calls is content; a call that is not well
/// formed is content too, unless it is the last one and `partial` (it may
/// yet complete).
pub fn scan_calls(
    syntax: &ToolSyntax,
    text: &[u8],
    markers: &[&[u8]],
    partial: bool,
) -> DialectScan {
    let reader = ValueReader { text, values: &syntax.values };
    let mut scan = DialectScan::default();
    let mut cursor = 0;
    while cursor < text.len() {
        let mut first: Option<(usize, &[u8])> = None;
        for &marker in markers {
            if let Some(at) = find(text, marker, cursor)
                && first.is_none_or(|(begin, _)| at < begin)
            {
                first = Some((at, marker));
            }
        }
        let Some((begin, marker)) = first else {
            return scan;
        };
        let mut at = begin + marker.len();
        let mut call = ScannedCall::default();
        let mut read = expect(text, &mut at, syntax.name_prefix.as_bytes());
        let mut name_end = None;
        if read == Read::Done {
            let delimiters =
                if syntax.name_delimiters.is_empty() { "{" } else { &syntax.name_delimiters };
            name_end = text
                .get(at..)
                .and_then(|rest| rest.iter().position(|c| delimiters.as_bytes().contains(c)))
                .map(|offset| at + offset);
            if !syntax.name_suffix.is_empty()
                && let Some(suffix) = find(text, syntax.name_suffix.as_bytes(), at)
            {
                name_end = Some(name_end.map_or(suffix, |end| end.min(suffix)));
            }
            match name_end {
                None => read = Read::End,
                Some(end) => {
                    call.name = text[at..end].to_vec();
                    at = end;
                    read = if call.name.is_empty() {
                        Read::Bad
                    } else {
                        expect(text, &mut at, syntax.name_suffix.as_bytes())
                    };
                }
            }
        }
        if read == Read::Done && !syntax.repeat_prefix.is_empty() {
            read = expect(text, &mut at, syntax.repeat_prefix.as_bytes());
            if read == Read::Done {
                read = expect(text, &mut at, &call.name.clone());
            }
            if read == Read::Done {
                read = expect(text, &mut at, syntax.repeat_suffix.as_bytes());
            }
        }
        let (mut open_key, mut open_value) = (String::new(), String::new());
        if read == Read::Done {
            if syntax.values.whitespace {
                reader.space(&mut at);
            }
            let arguments = &mut call.arguments;
            read = reader.members(
                &mut at,
                |key, value| arguments.push(argument(key, value)),
                Some((&mut open_key, &mut open_value)),
            );
        }
        if read == Read::Done {
            reader.space(&mut at);
            read = expect(text, &mut at, syntax.close.as_bytes());
        }
        if read == Read::Done {
            call.complete = true;
            call.valid = true;
            scan.spans.push((begin, at));
            scan.calls.push(call);
            cursor = at;
            continue;
        }
        if read == Read::End && partial {
            // The one unfinished call: its closed arguments and a string
            // still being written.
            if !call.name.is_empty() && name_end.is_some() {
                if !open_key.is_empty() {
                    call.unfinished = Some(ScannedArgument {
                        name: open_key.into_bytes(),
                        value: open_value.into_bytes(),
                        is_string: true,
                    });
                }
                scan.calls.push(call);
            }
            return scan;
        }
        // Not a call: the marker is content.
        cursor = begin + marker.len();
    }
    scan
}

/// `value` in `values`' spelling; false when a string cannot be spelled (it
/// holds the closing delimiter) (`Write`).
fn write(value: &Value, values: &ValueSyntax, out: &mut String) -> bool {
    let delimited = !values.string_open.is_empty() && !values.string_close.is_empty();
    let string = |text: &str, out: &mut String| {
        if !delimited {
            out.push_str(&Value::from(text).dump().unwrap_or_default());
            return true;
        }
        if text.contains(values.string_close.as_str()) {
            return false;
        }
        out.push_str(&values.string_open);
        out.push_str(text);
        out.push_str(&values.string_close);
        true
    };
    let separator = if values.whitespace { ", " } else { "," };
    if value.is_string() {
        return string(value.str(), out);
    }
    if value.is_object() {
        let mut members: Vec<(&String, &Value)> =
            value.members().iter().map(|(key, member)| (key, member)).collect();
        if values.sorted_keys {
            members.sort_by(|a, b| a.0.cmp(b.0));
        }
        out.push('{');
        for (i, (key, member)) in members.into_iter().enumerate() {
            if i > 0 {
                out.push_str(separator);
            }
            let bare = values.bare_keys
                && !key.is_empty()
                && !key.contains([':', '{', '}', '[', ']', ',', ' ', '\t', '\r', '\n', '"'])
                && !(delimited && key.starts_with(values.string_open.as_str()));
            if bare {
                out.push_str(key);
            } else {
                out.push_str(&Value::from(key.as_str()).dump().unwrap_or_default());
            }
            out.push_str(if values.whitespace { ": " } else { ":" });
            if !write(member, values, out) {
                return false;
            }
        }
        out.push('}');
        return true;
    }
    if value.is_array() {
        out.push('[');
        for (i, item) in value.items().iter().enumerate() {
            if i > 0 {
                out.push_str(separator);
            }
            if !write(item, values, out) {
                return false;
            }
        }
        out.push(']');
        return true;
    }
    out.push_str(&value.dump().unwrap_or_default());
    true
}

/// The package reader's calls (a JSON array of `{"function":{"name",
/// "arguments"}}`) spelled in `syntax`, as the model would have written
/// them. A call whose arguments it cannot spell is dropped with a log line,
/// as unreadable ones are (`WriteCalls`).
pub fn write_calls(syntax: &ToolSyntax, calls_json: &str) -> String {
    if calls_json.is_empty() {
        return String::new();
    }
    let calls = match json::parse_str(calls_json) {
        Ok(calls) => calls,
        Err(error) => {
            eprintln!("loom: dropped unreadable tool calls: {}", error.message());
            return String::new();
        }
    };
    let mut markup = String::new();
    let mut first = true;
    for call in calls.items() {
        let Some(function) = call.find("function") else {
            continue;
        };
        let name = function.member_str("name", "");
        let text = function.member_str("arguments", "");
        let arguments = json::parse_str(&text).unwrap_or(Value::Null);
        let mut spelled = String::new();
        if !arguments.is_object()
            || name.is_empty()
            || name.bytes().any(|c| syntax.name_delimiters.as_bytes().contains(&c))
            || !write(&arguments, &syntax.values, &mut spelled)
        {
            eprintln!("loom: dropped a tool call the package's syntax cannot spell ({name})");
            continue;
        }
        if !first {
            markup.push_str(&syntax.call_separator);
        }
        first = false;
        markup.push_str(&syntax.open);
        markup.push_str(&syntax.name_prefix);
        markup.push_str(&name);
        markup.push_str(&syntax.name_suffix);
        if !syntax.repeat_prefix.is_empty() {
            markup.push_str(&syntax.repeat_prefix);
            markup.push_str(&name);
            markup.push_str(&syntax.repeat_suffix);
        }
        markup.push_str(&spelled);
        markup.push_str(&syntax.close);
    }
    markup
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The calls `scan_calls` reads from `text` with the syntax of scanned
    /// format `index`.
    fn scan(index: usize, text: &str, partial: bool) -> DialectScan {
        let dialect = ScannedDialect::of(SCANNED_FORMATS[index].call_format).unwrap();
        let markers: Vec<&[u8]> = dialect.markers().iter().map(|m| m.as_bytes()).collect();
        dialect.scan(text.as_bytes(), &markers, partial)
    }

    fn text(bytes: &[u8]) -> &str {
        std::str::from_utf8(bytes).unwrap()
    }

    /// Every prefix of `text` up to the end of its first call (`end`): at
    /// most the one unfinished call, its arguments and its open string only
    /// growing, and nothing of the closing delimiter.
    fn prefixes_grow(index: usize, text_all: &str, end: usize, delimiter: Option<&str>) {
        let mut last_arguments = 0;
        let mut last_open = String::new();
        let mut saw_open = false;
        for n in 1..end {
            let partial = scan(index, &text_all[..n], true).calls;
            assert!(partial.len() <= 1, "prefix {n}");
            let Some(call) = partial.first() else {
                continue;
            };
            assert_eq!(text(&call.name), "get_weather", "prefix name");
            assert!(call.arguments.len() >= last_arguments, "arguments only grow");
            if call.arguments.len() > last_arguments {
                last_open.clear();
            }
            last_arguments = call.arguments.len();
            if let Some(unfinished) = &call.unfinished {
                saw_open = true;
                let value = text(&unfinished.value);
                assert!(value.starts_with(&last_open), "open string grows: '{value}'");
                if let Some(delimiter) = delimiter {
                    assert!(!value.contains(delimiter), "no closing delimiter: '{value}'");
                }
                last_open = value.to_owned();
            }
        }
        assert!(saw_open, "an open string streams");
    }

    /// Gemma 4's native calls stream through the scanned dialect
    /// (upstream's `TestScannedGemma4`).
    #[test]
    fn gemma4_calls_scan_and_write() {
        assert_eq!(SCANNED_FORMATS[0].call_format, "gemma4");
        let all = "<|tool_call>call:get_weather{city:<|\"|>Paris, \"FR\"<|\"|>,days:3,\
                   opts:{units:<|\"|>c<|\"|>,hours:[1,2]},ok:true}<tool_call|> and \
                   <|tool_call>call:noop{}<tool_call|>";
        let scanned = scan(0, all, false);
        assert_eq!((scanned.calls.len(), scanned.spans.len()), (2, 2), "two calls");
        let first = &scanned.calls[0];
        assert!(text(&first.name) == "get_weather" && first.complete && first.valid);
        let arguments: Vec<_> =
            first.arguments.iter().map(|a| (text(&a.name), text(&a.value), a.is_string)).collect();
        assert_eq!(
            arguments,
            [
                ("city", "Paris, \"FR\"", true),
                ("days", "3", false),
                ("opts", r#"{"units":"c","hours":[1,2]}"#, false),
                ("ok", "true", false),
            ]
        );
        assert!(text(&scanned.calls[1].name) == "noop" && scanned.calls[1].arguments.is_empty());
        assert_eq!(
            &all[scanned.spans[0].1..scanned.spans[1].0],
            " and ",
            "the text between calls is content"
        );
        prefixes_grow(0, all, all.find("<tool_call|>").unwrap() + 12, Some("<|"));
        // Malformed calls are content; a lone marker in prose too.
        assert!(scan(0, "<|tool_call>call:x{a:}<tool_call|>", false).calls.is_empty());
        assert!(scan(0, "<|tool_call> is a marker", false).calls.is_empty());
        assert_eq!(
            scan(0, "<|tool_call>call:x{a:1", true).calls.len(),
            1,
            "an unfinished call may still complete"
        );
        // The package reader's calls, spelled back natively, scan to the
        // same.
        let syntax = ScannedDialect::of("gemma4").unwrap().syntax();
        let markup = write_calls(
            syntax,
            r#"[{"function":{"name":"get_weather","arguments":"{\"days\":3,\"city\":\"Paris\",\"opts\":{\"b\":[true,null]}}"}},{"function":{"name":"bad","arguments":"{\"q\":\"x<|\\\"|>y\"}"}}]"#,
        );
        assert_eq!(
            markup,
            "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days:3,opts:{b:[true,null]}}\
             <tool_call|>"
        );
        let back = scan(0, &markup, false);
        assert!(back.calls.len() == 1 && back.calls[0].arguments.len() == 3);
    }

    /// Inkling 2's native calls stream through the scanned dialect
    /// (upstream's `TestScannedInkling2`; the runner's side is
    /// `runner_tests::inkling2_calls_stream_from_their_header`).
    #[test]
    fn inkling2_calls_scan_and_write() {
        assert_eq!(SCANNED_FORMATS[1].call_format, "inkling2");
        let all = "<|message_model|>get_weather<|content_invoke_tool_json|>\
                   {\"name\":\"get_weather\",\"args\":{\"city\":\"Paris, \\\"FR\\\"\",\"days\":3,\
                   \"opts\":{\"units\":\"c\",\"hours\":[1,2]},\"ok\":true}}\
                   <|end_message|><|message_model|>noop<|content_invoke_tool_json|>\
                   {\"name\":\"noop\",\"args\":{}}<|end_message|>";
        let scanned = scan(1, all, false);
        assert_eq!((scanned.calls.len(), scanned.spans.len()), (2, 2), "two calls");
        let first = &scanned.calls[0];
        assert!(text(&first.name) == "get_weather" && first.complete && first.valid);
        let arguments: Vec<_> =
            first.arguments.iter().map(|a| (text(&a.name), text(&a.value), a.is_string)).collect();
        assert_eq!(
            arguments,
            [
                ("city", "Paris, \"FR\"", true),
                ("days", "3", false),
                ("opts", r#"{"units":"c","hours":[1,2]}"#, false),
                ("ok", "true", false),
            ]
        );
        assert!(text(&scanned.calls[1].name) == "noop" && scanned.calls[1].arguments.is_empty());
        let spans = &scanned.spans;
        assert!(
            spans[0].0 == 0 && spans[0].1 == spans[1].0 && spans[1].1 == all.len(),
            "the calls cover the text"
        );
        prefixes_grow(1, all, all.find("<|end_message|>").unwrap() + 15, None);
        // Other messages start with the same opener: they are content. So
        // are a call whose repeated name differs and malformed arguments.
        assert!(
            scan(1, "<|message_model|><|content_text|>Hi<|end_message|>", false).calls.is_empty()
        );
        assert!(
            scan(1, "<|message_model|><|content_thinking|>x<|end_message|>", true).calls.is_empty()
        );
        assert!(
            scan(
                1,
                r#"<|message_model|>a<|content_invoke_tool_json|>{"name":"b","args":{}}<|end_message|>"#,
                false
            )
            .calls
            .is_empty(),
            "the name must repeat"
        );
        assert!(
            scan(
                1,
                r#"<|message_model|>a<|content_invoke_tool_json|>{"name":"a","args":{"q":}}<|end_message|>"#,
                false
            )
            .calls
            .is_empty()
        );
        assert_eq!(
            scan(
                1,
                r#"<|message_model|>a<|content_invoke_tool_json|>{"name":"a","args":{"q":1"#,
                true
            )
            .calls
            .len(),
            1,
            "an unfinished call may still complete"
        );
        // The package reader's calls, spelled back natively, scan to the
        // same.
        let syntax = ScannedDialect::of("inkling2").unwrap().syntax();
        let markup = write_calls(
            syntax,
            r#"[{"function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"days\":3}"}}]"#,
        );
        assert_eq!(
            markup,
            r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris","days":3}}<|end_message|>"#
        );
        let back = scan(1, &markup, false);
        assert!(back.calls.len() == 1 && back.calls[0].arguments.len() == 2);
    }
}
