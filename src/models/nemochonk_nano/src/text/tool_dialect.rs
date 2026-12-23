//! NemoChonk's reasoning and tool-call framing as the runner streams it
//! (`text/nemochonk_tool_dialect.{hpp,cpp}`).
//!
//! The model writes a turn as
//!
//! ```text
//! [THINK]REASONING[/THINK]ANSWER[TOOL_CALLS]NAME[ARGS]{...}[TOOL_CALLS]...</s>
//! ```
//!
//! where every bracketed spelling is one control token and the arguments are
//! in `json.dumps`' spelling (`", "` and `": "` separators), as the template
//! renders them. Reasoning keeps the literal `[THINK]` and `[/THINK]` (the
//! budget tags and the response parsers' delimiters). The server's tool
//! markers must contain `<` (its stream filter looks for calls only from a
//! `<` on), so the runner streams the call tokens under other names
//! ([`stream_spelling`]). The constraint vocabulary gives those tokens the
//! same text, so a grammar's call syntax (open `<[TOOL_CALLS]>`, NAME, name
//! suffix `<[ARGS]>`, the JSON object, no close) is spelled by the control
//! tokens. Decoding stays literal.

use std::sync::OnceLock;

use gufo_core::json_constraint::{ToolSyntax, ValueSyntax};
use gufo_core::text::{DialectScan, ScannedArgument, ScannedCall, ToolDialect};
use memchr::{memchr, memmem};

use super::chat_template::control;
use super::json;

/// The dialect's identity (`kId`).
pub const ID: &str = "nemochonk";

/// The streamed spelling of `[TOOL_CALLS]` (`kCalls`).
pub const CALLS: &str = "<[TOOL_CALLS]>";
/// The streamed spelling of `[ARGS]` (`kArgs`).
pub const ARGS: &str = "<[ARGS]>";
/// The streamed spelling of `[CALL_ID]` (`kCallId`).
pub const CALL_ID: &str = "<[CALL_ID]>";

/// Reasoning delimiters: the control tokens' own spellings.
pub const THINK_OPEN: &str = control::THINK;
pub const THINK_CLOSE: &str = control::THINK_END;

/// The text the runner streams for a control token spelled `spelling`
/// (`StreamSpelling`): the call tokens' stream names, every other token its
/// own spelling.
pub fn stream_spelling(spelling: &str) -> &str {
    match spelling {
        control::CALLS => CALLS,
        control::ARGS => ARGS,
        control::CALL_ID => CALL_ID,
        _ => spelling,
    }
}

/// The dialect the runner hands to the server (`MakeToolDialect`).
#[derive(Debug, Clone, Copy)]
pub struct NemoChonkDialect;

impl ToolDialect for NemoChonkDialect {
    fn id(&self) -> &str {
        ID
    }

    fn markers(&self) -> &'static [&'static str] {
        &[CALLS]
    }

    /// A call written inside a constrained reasoning phase ends it.
    fn reasoning_markers(&self) -> &'static [&'static str] {
        &[CALLS]
    }

    fn syntax(&self) -> &ToolSyntax {
        static SYNTAX: OnceLock<ToolSyntax> = OnceLock::new();
        SYNTAX.get_or_init(|| ToolSyntax {
            open: CALLS.to_owned(),
            name_suffix: ARGS.to_owned(),
            // No close: the call ends with its JSON object.
            name_delimiters: "<".to_owned(),
            values: ValueSyntax {
                // `json.dumps`' spelling: the template renders arguments
                // with ", " and ": " in schema order, so whitespace stays
                // allowed and keys unsorted.
                whitespace: true,
                sorted_keys: false,
                // The model writes arguments in its own order (official
                // serving constrains non-strict arguments to any object):
                // schema order would trap it in wide schemas, such as an
                // action and id after a status declared before the id.
                any_order_root: true,
                ..ValueSyntax::default()
            },
            reasoning_header: true,
            ..ToolSyntax::default()
        })
    }

    fn scan(&self, text: &[u8], _markers: &[&[u8]], partial: bool) -> DialectScan {
        scan_tool_calls(text, partial)
    }
}

/// The calls of a streamed text (`ScanToolCalls`): they start at
/// `<[TOOL_CALLS]>`, name the tool up to `<[ARGS]>` (an optional
/// `<[CALL_ID]>ID` between them is skipped) and end with their JSON object.
/// With `partial`, a call whose name is complete and whose object is still
/// open comes last, not `complete`, with its closed arguments and an open
/// string argument in `unfinished`. Malformed calls are text.
pub fn scan_tool_calls(text: &[u8], partial: bool) -> DialectScan {
    let next_call =
        |from: usize| memmem::find(&text[from..], CALLS.as_bytes()).map(|found| from + found);
    let mut scan = DialectScan::default();
    let mut at = next_call(0);
    while let Some(begin) = at {
        let arguments = begin + CALLS.len();
        let mut call = ScannedCall::default();
        match parse_call(&mut Cursor { text, at: arguments }, partial, &mut call) {
            Ok(end) => {
                call.complete = true;
                call.valid = true;
                scan.calls.push(call);
                scan.spans.push((begin, end));
                at = next_call(end);
            }
            Err(Stop::Incomplete) => {
                if partial && !call.name.is_empty() {
                    call.valid = true;
                    scan.calls.push(call);
                }
                break;
            }
            // The marker is text.
            Err(Stop::Malformed) => at = next_call(arguments),
        }
    }
    scan
}

/// Why a call was not read to its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stop {
    /// The text ends first; more of it may complete the call.
    Incomplete,
    Malformed,
}

/// A position in the scanned text.
struct Cursor<'t> {
    text: &'t [u8],
    at: usize,
}

impl<'t> Cursor<'t> {
    fn rest(&self) -> &'t [u8] {
        &self.text[self.at..]
    }

    /// The byte here, which more text may still bring.
    fn peek(&self) -> Result<u8, Stop> {
        self.text.get(self.at).copied().ok_or(Stop::Incomplete)
    }

    /// Reads `literal` (`Expect`).
    fn expect(&mut self, literal: &str) -> Result<(), Stop> {
        let (literal, rest) = (literal.as_bytes(), self.rest());
        if rest.starts_with(literal) {
            self.at += literal.len();
            Ok(())
        } else if literal.starts_with(rest) {
            Err(Stop::Incomplete)
        } else {
            Err(Stop::Malformed)
        }
    }

    /// Reads up to the next `<` of a text that must still bring one.
    fn until_marker(&mut self) -> Result<&'t [u8], Stop> {
        let rest = self.rest();
        let end = memchr(b'<', rest).ok_or(Stop::Incomplete)?;
        self.at += end;
        Ok(&rest[..end])
    }

    fn skip_space(&mut self) {
        self.at += self
            .rest()
            .iter()
            .take_while(|byte| matches!(byte, b' ' | b'\t' | b'\n' | b'\r'))
            .count();
    }

    /// Reads one JSON string, whose literal it returns (`SkipString`).
    fn string(&mut self) -> Result<&'t [u8], Stop> {
        let begin = self.at;
        if self.peek()? != b'"' {
            return Err(Stop::Malformed);
        }
        self.at += 1;
        loop {
            match self.peek()? {
                b'"' => {
                    self.at += 1;
                    return Ok(&self.text[begin..self.at]);
                }
                0..0x20 => return Err(Stop::Malformed),
                b'\\' => {
                    let escape = *self.text.get(self.at + 1).ok_or(Stop::Incomplete)?;
                    let end = self.at + if escape == b'u' { 6 } else { 2 };
                    if end > self.text.len() {
                        return Err(Stop::Incomplete);
                    }
                    self.at = end;
                }
                _ => self.at += 1,
            }
        }
    }

    /// Skips an object or array from its bracket on, with JSON whitespace
    /// between tokens (`SkipContainer`).
    fn skip_container(&mut self, close: u8, depth: usize) -> Result<(), Stop> {
        if depth > MAX_DEPTH {
            return Err(Stop::Malformed);
        }
        self.at += 1;
        let mut first = true;
        while self.next_member(close, &mut first)? {
            if close == b'}' {
                self.string()?;
                self.skip_colon()?;
            }
            self.skip_value(depth + 1)?;
        }
        Ok(())
    }

    /// Moves to the next member of a container that `close` ends, past the
    /// comma after an earlier one; false past the end of the container.
    fn next_member(&mut self, close: u8, first: &mut bool) -> Result<bool, Stop> {
        self.skip_space();
        if self.peek()? == close {
            self.at += 1;
            return Ok(false);
        }
        if !std::mem::take(first) {
            if self.peek()? != b',' {
                return Err(Stop::Malformed);
            }
            self.at += 1;
            self.skip_space();
            self.peek()?;
        }
        Ok(true)
    }

    /// Skips the colon between an object's key and value.
    fn skip_colon(&mut self) -> Result<(), Stop> {
        self.skip_space();
        if self.peek()? != b':' {
            return Err(Stop::Malformed);
        }
        self.at += 1;
        self.skip_space();
        Ok(())
    }

    /// Skips one JSON value (`SkipValue`).
    fn skip_value(&mut self, depth: usize) -> Result<(), Stop> {
        match self.peek()? {
            b'"' => self.string().map(|_| ()),
            b'{' => self.skip_container(b'}', depth),
            b'[' => self.skip_container(b']', depth),
            b't' => self.expect("true"),
            b'f' => self.expect("false"),
            b'n' => self.expect("null"),
            b'-' | b'0'..=b'9' => {
                self.at += self
                    .rest()
                    .iter()
                    .take_while(|b| matches!(b, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'))
                    .count();
                // At the end of the text the number may continue.
                self.peek().map(|_| ())
            }
            _ => Err(Stop::Malformed),
        }
    }
}

/// Containers nested deeper than this are malformed.
const MAX_DEPTH: usize = 128;

/// The text of a JSON string literal.
fn string_text(literal: &[u8]) -> Result<Vec<u8>, Stop> {
    match json::parse(literal) {
        Ok(json::Value::String(text)) => Ok(text.into_bytes()),
        _ => Err(Stop::Malformed),
    }
}

/// Reads one call from behind its marker into `call` and returns its end
/// (`ParseCall`). A call that stops early keeps what was read of it.
fn parse_call(
    cursor: &mut Cursor<'_>,
    partial: bool,
    call: &mut ScannedCall,
) -> Result<usize, Stop> {
    let name = cursor.until_marker()?;
    match cursor.expect(CALL_ID) {
        Ok(()) => {
            cursor.until_marker()?;
        }
        Err(Stop::Incomplete) => return Err(Stop::Incomplete),
        Err(Stop::Malformed) => {}
    }
    cursor.expect(ARGS)?;
    if name.is_empty() {
        return Err(Stop::Malformed);
    }
    call.name = name.to_vec();
    cursor.skip_space();
    if cursor.peek()? != b'{' {
        return Err(Stop::Malformed);
    }
    cursor.at += 1;
    let mut first = true;
    while cursor.next_member(b'}', &mut first)? {
        let name = string_text(cursor.string()?)?;
        cursor.skip_colon()?;
        let is_string = cursor.peek()? == b'"';
        let begin = cursor.at;
        match cursor.skip_value(0) {
            Ok(()) => {}
            Err(Stop::Incomplete) if partial && is_string => {
                let value = decode_partial_string(&cursor.text[begin + 1..]);
                call.unfinished = Some(ScannedArgument { name, value, is_string });
                return Err(Stop::Incomplete);
            }
            Err(stop) => return Err(stop),
        }
        let literal = &cursor.text[begin..cursor.at];
        let value = if is_string {
            string_text(literal)?
        } else {
            json::parse(literal).map_err(|_| Stop::Malformed)?;
            literal.to_vec()
        };
        call.arguments.push(ScannedArgument { name, value, is_string });
    }
    Ok(cursor.at)
}

/// Decodes the body of a JSON string that may be cut off, without an
/// incomplete escape at its end (`DecodePartialString`).
fn decode_partial_string(body: &[u8]) -> Vec<u8> {
    let unquoted = |escape: &[u8]| string_text(&[b"\"", escape, b"\""].concat());
    let mut out = Vec::with_capacity(body.len());
    let mut at = 0;
    while let Some(&byte) = body.get(at) {
        if byte != b'\\' {
            out.push(byte);
            at += 1;
            continue;
        }
        let Some(&escape) = body.get(at + 1) else {
            break;
        };
        if escape != b'u' {
            out.push(match escape {
                b'n' => b'\n',
                b't' => b'\t',
                b'r' => b'\r',
                b'b' => 0x08,
                b'f' => 0x0C,
                other => other,
            });
            at += 2;
            continue;
        }
        let Some(single) = body.get(at..at + 6) else {
            break;
        };
        if let Ok(text) = unquoted(single) {
            out.extend(text);
            at += 6;
            continue;
        }
        // A high surrogate waits for its pair.
        let Some(pair) = body.get(at..at + 12) else {
            break;
        };
        match unquoted(pair) {
            Ok(text) => {
                out.extend(text);
                at += 12;
            }
            Err(_) => at += 6,
        }
    }
    out
}
