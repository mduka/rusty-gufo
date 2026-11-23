//! The minimal ordered JSON value of the server and tools
//! (`src/core/json.hpp`): object members keep their order, numbers are
//! `f64`, parsing (gufo-json, as in C++) rejects duplicate keys, invalid
//! UTF-8, unpaired surrogates and nesting deeper than 128, and
//! serialisation writes numbers like
//! `std::to_chars` and escapes only quotes, backslashes and control bytes.
//! Its output and error messages are part of the HTTP contract.

use crate::text::{Error, Result};

/// How [`Value::dump_with`] and [`Value::tojson_with`] write numbers that
/// [`parse`] read (`Value::Numbers`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Numbers {
    /// Every number spelled from its `f64`.
    #[default]
    Canonical,
    /// The token `parse` read, as llama.cpp returns tool-call arguments:
    /// `9007199254740993`, `1.0`, `1e5` and `-0.0` round-trip unchanged.
    AsParsed,
}

#[derive(Debug, Clone, Default)]
pub enum Value {
    #[default]
    Null,
    Bool(bool),
    /// A number, and the token [`parse`] read it from where the canonical
    /// spelling would differ. Numbers built from Rust values have none;
    /// equality compares the `f64` only.
    Number(f64, Option<Box<str>>),
    String(String),
    Array(Vec<Value>),
    Object(Vec<(String, Value)>),
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Number(a, _), Self::Number(b, _)) => a == b,
            (Self::String(a), Self::String(b)) => a == b,
            (Self::Array(a), Self::Array(b)) => a == b,
            (Self::Object(a), Self::Object(b)) => a == b,
            _ => false,
        }
    }
}

impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

impl From<f64> for Value {
    fn from(v: f64) -> Self {
        Self::Number(v, None)
    }
}

impl From<f32> for Value {
    fn from(v: f32) -> Self {
        Self::Number(f64::from(v), None)
    }
}

macro_rules! from_integer {
    ($($t:ty),*) => {$(
        impl From<$t> for Value {
            fn from(v: $t) -> Self {
                Self::Number(v as f64, None)
            }
        }
    )*};
}
from_integer!(i32, i64, u32, u64, usize);

impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Self::String(v.to_owned())
    }
}

impl From<String> for Value {
    fn from(v: String) -> Self {
        Self::String(v)
    }
}

impl From<&String> for Value {
    fn from(v: &String) -> Self {
        Self::String(v.clone())
    }
}

impl From<Vec<Value>> for Value {
    fn from(v: Vec<Value>) -> Self {
        Self::Array(v)
    }
}

impl Value {
    pub fn object() -> Self {
        Self::Object(Vec::new())
    }

    pub fn array() -> Self {
        Self::Array(Vec::new())
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    pub fn is_bool(&self) -> bool {
        matches!(self, Self::Bool(_))
    }

    pub fn is_number(&self) -> bool {
        matches!(self, Self::Number(..))
    }

    pub fn is_string(&self) -> bool {
        matches!(self, Self::String(_))
    }

    pub fn is_array(&self) -> bool {
        matches!(self, Self::Array(_))
    }

    pub fn is_object(&self) -> bool {
        matches!(self, Self::Object(_))
    }

    /// The member for `key`, inserting null if absent; a non-object becomes
    /// an empty object first (`operator[]`).
    pub fn member_mut(&mut self, key: &str) -> &mut Value {
        if !self.is_object() {
            *self = Self::object();
        }
        let Self::Object(members) = self else {
            unreachable!("value was just made an object")
        };
        let index = match members.iter().position(|(k, _)| k == key) {
            Some(index) => index,
            None => {
                members.push((key.to_owned(), Value::Null));
                members.len() - 1
            }
        };
        &mut members[index].1
    }

    /// Sets member `key` (`value[key] = v`), keeping its position if present.
    pub fn set(&mut self, key: &str, value: impl Into<Value>) {
        *self.member_mut(key) = value.into();
    }

    /// Builder form of `set`.
    pub fn with(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.set(key, value);
        self
    }

    pub fn find(&self, key: &str) -> Option<&Value> {
        match self {
            Self::Object(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn contains(&self, key: &str) -> bool {
        self.find(key).is_some()
    }

    /// The members of an object, empty for other values.
    pub fn members(&self) -> &[(String, Value)] {
        match self {
            Self::Object(members) => members,
            _ => &[],
        }
    }

    /// Appends a member without checking for an existing key; a non-object
    /// becomes an empty object first.
    pub fn append_member(&mut self, key: impl Into<String>, value: impl Into<Value>) {
        if !self.is_object() {
            *self = Self::object();
        }
        if let Self::Object(members) = self {
            members.push((key.into(), value.into()));
        }
    }

    /// The string member `key`, or `default` when missing or not a string.
    pub fn member_str(&self, key: &str, default: &str) -> String {
        match self.find(key) {
            Some(Self::String(s)) => s.clone(),
            _ => default.to_owned(),
        }
    }

    pub fn member_size(&self, key: &str, default: usize) -> usize {
        match self.find(key) {
            Some(v @ Self::Number(..)) => v.as_size(default),
            _ => default,
        }
    }

    pub fn member_double(&self, key: &str, default: f64) -> f64 {
        match self.find(key) {
            Some(Self::Number(n, _)) => *n,
            _ => default,
        }
    }

    /// Appends to an array; a non-array becomes an empty array first.
    pub fn push(&mut self, value: impl Into<Value>) {
        if !self.is_array() {
            *self = Self::array();
        }
        if let Self::Array(items) = self {
            items.push(value.into());
        }
    }

    /// The items of an array, empty for other values.
    pub fn items(&self) -> &[Value] {
        match self {
            Self::Array(items) => items,
            _ => &[],
        }
    }

    /// Items of an array, members of an object, zero otherwise.
    pub fn len(&self) -> usize {
        match self {
            Self::Array(items) => items.len(),
            Self::Object(members) => members.len(),
            _ => 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_bool(&self, default: bool) -> bool {
        match self {
            Self::Bool(b) => *b,
            _ => default,
        }
    }

    pub fn as_double(&self, default: f64) -> f64 {
        match self {
            Self::Number(n, _) => *n,
            _ => default,
        }
    }

    /// A nonnegative integral number below 2^64, else `default`.
    pub fn as_size(&self, default: usize) -> usize {
        match self {
            Self::Number(n, _)
                if n.is_finite()
                    && *n >= 0.0
                    && n.floor() == *n
                    && *n < 18_446_744_073_709_551_616.0 =>
            {
                *n as usize
            }
            _ => default,
        }
    }

    /// The string payload, empty for other values.
    pub fn str(&self) -> &str {
        match self {
            Self::String(s) => s,
            _ => "",
        }
    }

    pub fn get_str(&self, default: &str) -> String {
        match self {
            Self::String(s) => s.clone(),
            _ => default.to_owned(),
        }
    }

    /// Serialises compactly; fails on non-finite numbers.
    pub fn dump(&self) -> Result<String> {
        self.dump_with(Numbers::Canonical)
    }

    /// [`Value::dump`] with parsed numbers written as `numbers` says.
    pub fn dump_with(&self, numbers: Numbers) -> Result<String> {
        let mut out = String::new();
        self.dump_to(&mut out, false, numbers)?;
        Ok(out)
    }

    /// Jinja's `tojson` spelling, as Python's `json.dumps(ensure_ascii=False)`
    /// writes it: ", " between items and ": " after keys. Chat templates
    /// render non-string tool arguments this way, so models generate it.
    pub fn tojson(&self) -> Result<String> {
        self.tojson_with(Numbers::Canonical)
    }

    /// [`Value::tojson`] with parsed numbers written as `numbers` says.
    pub fn tojson_with(&self, numbers: Numbers) -> Result<String> {
        let mut out = String::new();
        self.dump_to(&mut out, true, numbers)?;
        Ok(out)
    }

    fn dump_to(&self, out: &mut String, spaced: bool, numbers: Numbers) -> Result<()> {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(_, Some(token)) if numbers == Numbers::AsParsed => out.push_str(token),
            Self::Number(n, _) => {
                if !n.is_finite() {
                    return Err(Error::invalid("JSON numbers must be finite"));
                }
                // Integers keep their decimal spelling, as Python's
                // json.dumps and chat templates write them. The shortest
                // round-trip form would spell 100000 as 1e+05: clients that
                // declared an integer get a float, and replayed tool calls
                // no longer match the tokens the model generated.
                const EXACT_INTEGERS: f64 = 9_007_199_254_740_992.0; // 2^53
                if n.trunc() == *n
                    && n.abs() <= EXACT_INTEGERS
                    && !(*n == 0.0 && n.is_sign_negative())
                {
                    out.push_str(&(*n as i64).to_string());
                } else {
                    out.push_str(&format_number(*n));
                }
            }
            Self::String(s) => {
                out.push('"');
                escape_into(s, out);
                out.push('"');
            }
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(if spaced { ", " } else { "," });
                    }
                    item.dump_to(out, spaced, numbers)?;
                }
                out.push(']');
            }
            Self::Object(members) => {
                out.push('{');
                for (i, (key, value)) in members.iter().enumerate() {
                    if i > 0 {
                        out.push_str(if spaced { ", " } else { "," });
                    }
                    out.push('"');
                    escape_into(key, out);
                    out.push_str(if spaced { "\": " } else { "\":" });
                    value.dump_to(out, spaced, numbers)?;
                }
                out.push('}');
            }
        }
        Ok(())
    }
}

/// Copies runs of plain bytes whole: every escaped character is ASCII, and
/// UTF-8 lead and continuation bytes are never below 0x80, so each escape
/// sits on a character boundary.
fn escape_into(s: &str, out: &mut String) {
    let mut plain = 0;
    for (i, &byte) in s.as_bytes().iter().enumerate() {
        let escape = match byte {
            b'"' => "\\\"",
            b'\\' => "\\\\",
            0x08 => "\\b",
            0x0c => "\\f",
            b'\n' => "\\n",
            b'\r' => "\\r",
            b'\t' => "\\t",
            0..0x20 => "",
            _ => continue,
        };
        out.push_str(&s[plain..i]);
        if escape.is_empty() {
            out.push_str(&format!("\\u{byte:04x}"));
        } else {
            out.push_str(escape);
        }
        plain = i + 1;
    }
    out.push_str(&s[plain..]);
}

/// `std::to_chars(double)` without a format: the shortest round-trip digits
/// in fixed or scientific notation, whichever is shorter (fixed on a tie);
/// fixed integers print their exact value, exponents have a sign and at
/// least two digits.
pub fn format_number(value: f64) -> String {
    if value == 0.0 {
        return if value.is_sign_negative() { "-0" } else { "0" }.to_owned();
    }
    let sign = if value < 0.0 { "-" } else { "" };
    let scientific = format!("{:e}", value.abs());
    let (mantissa, exponent) = scientific
        .split_once('e')
        .unwrap_or((scientific.as_str(), "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(|c| c.is_ascii_digit()).collect();
    let digits = digits.trim_end_matches('0');
    let digits = if digits.is_empty() { "0" } else { digits };

    let mut sci = String::from(sign);
    sci.push_str(&digits[..1]);
    if digits.len() > 1 {
        sci.push('.');
        sci.push_str(&digits[1..]);
    }
    sci.push('e');
    sci.push(if exponent < 0 { '-' } else { '+' });
    sci.push_str(&format!("{:02}", exponent.unsigned_abs()));

    let count = digits.len() as i32;
    let mut fixed = String::from(sign);
    if exponent >= count - 1 {
        // An integer: print its exact value (it fits u128 wherever fixed can
        // win, i.e. below about 1e22).
        if exponent < 38 {
            fixed.push_str(&exact_integer(value.abs()));
        } else {
            return sci;
        }
    } else if exponent >= 0 {
        let split = (exponent + 1) as usize;
        fixed.push_str(&digits[..split]);
        fixed.push('.');
        fixed.push_str(&digits[split..]);
    } else {
        fixed.push_str("0.");
        for _ in 0..(-exponent - 1) {
            fixed.push('0');
        }
        fixed.push_str(digits);
    }
    if fixed.len() <= sci.len() { fixed } else { sci }
}

/// The exact decimal value of an integral double below 2^128.
fn exact_integer(value: f64) -> String {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1 << 52) - 1);
    let (mantissa, shift) = if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1 << 52), exponent - 1075)
    };
    let mantissa = u128::from(mantissa);
    let integer = if shift >= 0 {
        mantissa << shift
    } else {
        mantissa >> (-shift)
    };
    integer.to_string()
}

/// Parses `text` with gufo-json, as `gufo::json::parse` does: strict UTF-8,
/// unique keys, at most 128 nested arrays and objects, finite numbers.
/// Errors are `runtime` with a `JSON parse error: ...` message.
pub fn parse(text: &[u8]) -> Result<Value> {
    let mut builder = Builder::default();
    match gufo_json::parse(text, &mut builder) {
        Ok(()) => builder.root.ok_or_else(failed),
        Err(gufo_json::Failure::Rejected(reason)) => Err(parse_error(reason)),
        Err(gufo_json::Failure::NoMemory) => Err(Error::runtime("std::bad_alloc")),
        Err(gufo_json::Failure::Stopped) => Err(failed()),
    }
}

/// `parse` over text.
pub fn parse_str(text: &str) -> Result<Value> {
    parse(text.as_bytes())
}

fn parse_error(message: &str) -> Error {
    Error::runtime(format!("JSON parse error: {message}"))
}

/// The parser reported an event sequence the builder cannot place, which a
/// well-formed sequence never is (C++'s `std::logic_error`).
fn failed() -> Error {
    Error::logic("JSON parser failed")
}

/// An open array or object, and the key of an object's next member.
enum Open {
    Array(Vec<Value>),
    Object(Vec<(String, Value)>, Option<String>),
}

/// Builds the value tree from the parser's events (`detail::Parser`): open
/// arrays and objects wait on a stack until their end event, then join
/// their parent.
#[derive(Default)]
struct Builder {
    open: Vec<Open>,
    root: Option<Value>,
}

impl Builder {
    /// Places a finished value: in the innermost array, as the innermost
    /// object's pending member, or as the root.
    fn place(&mut self, value: Value) -> std::result::Result<(), gufo_json::Stopped> {
        match self.open.last_mut() {
            None if self.root.is_none() => self.root = Some(value),
            Some(Open::Array(items)) => items.push(value),
            Some(Open::Object(members, key)) => {
                members.push((key.take().ok_or(gufo_json::Stopped)?, value));
            }
            None => return Err(gufo_json::Stopped),
        }
        Ok(())
    }
}

/// Decoded text, which the parser has validated as UTF-8.
fn text(bytes: &[u8]) -> std::result::Result<String, gufo_json::Stopped> {
    std::str::from_utf8(bytes)
        .map(str::to_owned)
        .map_err(|_| gufo_json::Stopped)
}

impl gufo_json::Sink for Builder {
    fn event(
        &mut self,
        event: gufo_json::Event<'_>,
    ) -> std::result::Result<(), gufo_json::Stopped> {
        use gufo_json::Event;
        match event {
            Event::Null => self.place(Value::Null),
            Event::Bool(value) => self.place(Value::Bool(value)),
            Event::Number(value, token) => {
                // Integers of at most 15 digits are exact and spelled
                // canonically as read; only other tokens are kept, so arrays
                // of token IDs allocate nothing per number.
                let digits = token.strip_prefix(b"-").unwrap_or(token);
                let canonical = digits.len() <= 15 && digits.iter().all(u8::is_ascii_digit);
                let spelled = if canonical {
                    None
                } else {
                    Some(text(token)?.into_boxed_str())
                };
                self.place(Value::Number(value, spelled))
            }
            Event::String(bytes) => self.place(Value::String(text(bytes)?)),
            Event::Key(bytes) => match self.open.last_mut() {
                Some(Open::Object(_, key)) => {
                    *key = Some(text(bytes)?);
                    Ok(())
                }
                _ => Err(gufo_json::Stopped),
            },
            Event::BeginArray => {
                self.open.push(Open::Array(Vec::new()));
                Ok(())
            }
            Event::BeginObject => {
                self.open.push(Open::Object(Vec::new(), None));
                Ok(())
            }
            Event::End => match self.open.pop() {
                Some(Open::Array(items)) => self.place(Value::Array(items)),
                Some(Open::Object(members, None)) => self.place(Value::Object(members)),
                _ => Err(gufo_json::Stopped),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::ErrorKind;

    fn expect_invalid(input: &[u8]) {
        let error = parse(input).expect_err("malformed JSON is rejected");
        assert_eq!(error.kind(), ErrorKind::Runtime, "{input:?}");
    }

    #[test]
    fn numbers() {
        for number in [
            0.0,
            -0.0,
            0.123_456_789_012_345_68,
            9_007_199_254_740_991.0,
            1e-100,
            1e100,
            f64::MAX,
            f64::MIN_POSITIVE,
            5e-324,
        ] {
            let serialized = Value::from(number).dump().expect("dump");
            let parsed = parse(serialized.as_bytes()).expect("parse").as_double(1.0);
            assert_eq!(parsed.to_bits(), number.to_bits(), "{serialized}");
        }
        for number in [-1.0, 1.5, 1e100, 2f64.powi(64), f64::INFINITY, f64::NAN] {
            assert_eq!(Value::from(number).as_size(777), 777);
        }
        assert_eq!(Value::from(0).as_size(777), 0);
        assert_eq!(Value::from(4096).as_size(777), 4096);
        let largest = f64::from_bits(2f64.powi(64).to_bits() - 1);
        assert_eq!(Value::from(largest).as_size(777), largest as usize);
        for number in [f64::INFINITY, f64::NAN] {
            let error = Value::from(number).dump().expect_err("non-finite");
            assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        }
        assert_eq!(Value::from(1.25).dump().expect("dump"), "1.25");
    }

    #[test]
    fn parsed_numbers_keep_their_spelling() {
        // `AsParsed` writes the token parse read; an f64 would change it.
        let as_parsed = |value: &Value| value.dump_with(Numbers::AsParsed).expect("dump");
        for input in [
            "9007199254740993",
            "1.0",
            "1e5",
            "1E+05",
            "-0.0",
            "-0",
            "2.50",
            "1e-7",
            "0.1234567",
            "18446744073709551615",
            "100000",
        ] {
            let value = parse_str(input).expect("parse");
            assert_eq!(as_parsed(&value), input);
            assert_eq!(value.tojson_with(Numbers::AsParsed).expect("tojson"), input);
        }
        let nested = parse_str(r#"{"a":[1.0, {"b":1e5}],"c":-0.0}"#).expect("parse");
        assert_eq!(as_parsed(&nested), r#"{"a":[1.0,{"b":1e5}],"c":-0.0}"#);
        assert_eq!(
            nested.dump().expect("dump"),
            r#"{"a":[1,{"b":100000}],"c":-0}"#
        );
        assert_eq!(
            parse_str(r#"{"a":[1.0,{"b":1e5}]}"#)
                .expect("parse")
                .tojson_with(Numbers::AsParsed)
                .expect("tojson"),
            r#"{"a": [1.0, {"b": 1e5}]}"#
        );
        assert_eq!(
            parse_str("9007199254740993").expect("parse").as_double(0.0),
            9_007_199_254_740_992.0
        );
        // Equality compares values, not spellings.
        assert_eq!(parse_str("1.0").expect("parse"), Value::from(1));
        // Numbers built from Rust values, or replacing a parsed one, are
        // canonical.
        assert_eq!(as_parsed(&Value::from(1.0)), "1");
        let mut edited = parse_str(r#"{"n":1.0}"#).expect("parse");
        edited.set("n", 2.0);
        assert_eq!(as_parsed(&edited), r#"{"n":2}"#);
        let mut renamed = parse_str(r#"{"n":"text"}"#).expect("parse");
        renamed.set("n", 1.0);
        assert_eq!(as_parsed(&renamed), r#"{"n":1}"#);
    }

    #[test]
    fn numbers_format_like_to_chars() {
        // Pairs from libstdc++ `std::to_chars` (GCC 15).
        let cases = [
            (0.0, "0"),
            (-0.0, "-0"),
            (1.0, "1"),
            (0.1, "0.1"),
            (1e21, "1e+21"),
            (1e-7, "1e-07"),
            (0.0001, "1e-04"),
            (0.001, "0.001"),
            (123_456_789.0, "123456789"),
            (1e15, "1e+15"),
            (1e16, "1e+16"),
            (1e17, "1e+17"),
            (1.5e300, "1.5e+300"),
            (5e-324, "5e-324"),
            (2.225_073_858_507_201_4e-308, "2.2250738585072014e-308"),
            (1234.5678, "1234.5678"),
            (100.0, "100"),
            (1e22, "1e+22"),
            (12_345_678_901_234_567_890.0, "12345678901234567168"),
            (0.300_000_000_000_000_04, "0.30000000000000004"),
            (1e-5, "1e-05"),
            (3.14e-10, "3.14e-10"),
            (65536.0, "65536"),
            (1e5, "1e+05"),
            (1e6, "1e+06"),
            (1e20, "1e+20"),
            (-2.5, "-2.5"),
        ];
        for (value, expected) in cases {
            assert_eq!(format_number(value), expected, "{value:e}");
        }
    }

    #[test]
    fn integers_keep_their_decimal_spelling() {
        // Python's json.dumps and chat templates spell integers in decimal,
        // not as the shortest round-trip form 1e+05.
        for (input, expected) in [
            ("100000", "100000"),
            ("-1000000", "-1000000"),
            ("1e+05", "100000"),
            ("1E5", "100000"),
            ("1.0", "1"),
            ("1e15", "1000000000000000"),
            ("9007199254740992", "9007199254740992"),
            ("-0", "-0"),
            ("0.5", "0.5"),
            ("12345.678", "12345.678"),
            ("1e16", "1e+16"),
            ("1e-7", "1e-07"),
        ] {
            let value = parse_str(input).unwrap();
            assert_eq!(value.dump().unwrap(), expected, "{input}");
            assert_eq!(value.tojson().unwrap(), expected, "{input}");
        }
        assert_eq!(Value::from(100_000).dump().unwrap(), "100000");
        assert_eq!(
            parse_str(r#"{"limit":100000}"#).unwrap().tojson().unwrap(),
            r#"{"limit": 100000}"#
        );
    }

    #[test]
    fn structures() {
        for c in 0u8..0x20 {
            expect_invalid(&[b'"', c, b'"']);
        }
        let bad: [&[u8]; 9] = [
            b"\x80",
            b"\xC0\xAF",
            b"\xE0\x80\xAF",
            b"\xED\xA0\x80",
            b"\xF4\x90\x80\x80",
            b"\xF5\x80\x80\x80",
            b"\xC2",
            b"\xE2\x82",
            b"\xC2x",
        ];
        for bytes in bad {
            expect_invalid(&[b"\"", bytes, b"\""].concat());
            expect_invalid(&[b"{\"", bytes, b"\":0}"].concat());
        }
        let utf8 = "\u{80}\u{800}\u{10FFFF}";
        assert_eq!(
            parse(format!("\"{utf8}\"").as_bytes())
                .expect("parse")
                .str(),
            utf8
        );
        for input in [
            "",
            "01",
            "1.",
            "+1",
            "1e999",
            "1e-400",
            "[1,]",
            "{\"x\":1,}",
            r#"{"x":1,"x":2}"#,
            r#"{"x":1,"x":2}"#,
            r#""\uD800""#,
            r#""\uDC00""#,
            r#""\uD800A""#,
            r#""\uD800\uD800""#,
            "true false",
        ] {
            expect_invalid(input.as_bytes());
        }
        let unicode = parse_str(r#"{"text":"😀\n\t\\\""}"#).expect("parse");
        assert_eq!(unicode.member_str("text", ""), "\u{1F600}\n\t\\\"");
        assert_eq!(
            parse_str(&unicode.dump().expect("dump"))
                .expect("parse")
                .member_str("text", ""),
            unicode.member_str("text", "")
        );
        let ordered = parse_str(r#"{"z":1,"a":[true,null,{"n":2}]}"#).expect("parse");
        assert_eq!(ordered.members()[0].0, "z");
        assert_eq!(ordered.members()[1].0, "a");
        assert_eq!(
            ordered.dump().expect("dump"),
            r#"{"z":1,"a":[true,null,{"n":2}]}"#
        );
        let bounded = format!("{}null{}", "[".repeat(128), "]".repeat(128));
        assert!(parse_str(&bounded).expect("parse").is_array());
        expect_invalid(format!("[{bounded}]").as_bytes());
        let wide = format!(
            "{{{}}}",
            (0..4096)
                .map(|i| format!("\"{i}\":{i}"))
                .collect::<Vec<_>>()
                .join(",")
        );
        let metadata = parse_str(&wide).expect("parse");
        assert_eq!(metadata.len(), 4096);
        assert_eq!(metadata.member_size("4095", 0), 4095);
    }

    /// Jinja `tojson`, as Python `json.dumps(ensure_ascii=False)` and
    /// llama.cpp's Jinja runtime write it: spaced separators, raw UTF-8,
    /// ordered keys.
    #[test]
    fn tojson_spaces_separators() {
        let ordered = parse_str(r#"{"z":1,"a":[true,null,{"n":2}]}"#).unwrap();
        assert_eq!(
            ordered.tojson().unwrap(),
            r#"{"z": 1, "a": [true, null, {"n": 2}]}"#
        );
        assert_eq!(
            parse_str(r#"{"e":[],"o":{},"t":"\u00e9\n"}"#)
                .unwrap()
                .tojson()
                .unwrap(),
            "{\"e\": [], \"o\": {}, \"t\": \"\u{e9}\\n\"}"
        );
    }

    #[test]
    fn errors_carry_the_cpp_messages() {
        let error = parse(b"{\"a\":}").expect_err("invalid");
        assert_eq!(error.message(), "JSON parse error: bad number");
        let error = parse(b"[1").expect_err("invalid");
        assert_eq!(error.message(), "JSON parse error: unterminated array");
    }

    #[test]
    fn escaping_keeps_non_ascii_and_escapes_controls() {
        let value = Value::object().with("t", "é\u{1}/\"").with("n", 3);
        assert_eq!(
            value.dump().expect("dump"),
            "{\"t\":\"é\\u0001/\\\"\",\"n\":3}"
        );
    }

    /// The run-copying escape equals escaping character by character.
    #[test]
    fn escaping_every_ascii_byte_between_non_ascii() {
        let mut text = String::new();
        for byte in 0u8..0x80 {
            text.push(char::from(byte));
            text.push_str("é中😀");
        }
        let mut escaped = String::new();
        escape_into(&text, &mut escaped);
        let mut expected = String::new();
        for c in text.chars() {
            match c {
                '"' => expected.push_str("\\\""),
                '\\' => expected.push_str("\\\\"),
                '\u{8}' => expected.push_str("\\b"),
                '\u{c}' => expected.push_str("\\f"),
                '\n' => expected.push_str("\\n"),
                '\r' => expected.push_str("\\r"),
                '\t' => expected.push_str("\\t"),
                c if (c as u32) < 0x20 => expected.push_str(&format!("\\u{:04x}", c as u32)),
                c => expected.push(c),
            }
        }
        assert_eq!(escaped, expected);
    }
}
