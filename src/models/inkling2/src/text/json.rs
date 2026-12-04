//! A small insertion-ordered JSON value with Python's `json` semantics:
//! integers of any size, floats, and a writer with `json.dumps`' spelling
//! (`ensure_ascii=False`, `repr()` floats, optional `sort_keys`, custom
//! separators), on which the chat template relies (`text/json.hpp`,
//! `text/json.cpp`). Parsing is Gufo's JSON parser (gufo-json), as in C++;
//! the writer stays this module's, since gufo-json spells numbers and
//! separators as C++ `json::Value::dump` does, not as Python.

use std::fmt::Write as _;

/// `json::Value`. Accessors of another kind answer as the C++ fields do:
/// empty, false or absent.
#[derive(Debug, Clone, Default, PartialEq)]
pub enum Value {
    #[default]
    Null,
    Bool(bool),
    /// A canonical integer lexeme of any size.
    Int(String),
    Double(f64),
    String(String),
    Array(Vec<Value>),
    /// Members in insertion order.
    Object(Vec<(String, Value)>),
}

impl Value {
    pub fn int(n: i64) -> Self {
        Self::Int(n.to_string())
    }

    pub fn string(s: impl Into<String>) -> Self {
        Self::String(s.into())
    }

    pub fn object() -> Self {
        Self::Object(Vec::new())
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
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

    /// The boolean; false for other kinds (`AsBool`).
    pub fn as_bool(&self) -> bool {
        matches!(self, Self::Bool(true))
    }

    /// The number as a double; an integer through `strtod`, 0 for other
    /// kinds (`AsDouble`).
    pub fn as_double(&self) -> f64 {
        match self {
            Self::Double(d) => *d,
            Self::Int(digits) => digits.parse().unwrap_or(0.0),
            _ => 0.0,
        }
    }

    /// A string's text or an integer's lexeme; empty for other kinds
    /// (`str`).
    pub fn str(&self) -> &str {
        match self {
            Self::String(s) | Self::Int(s) => s,
            _ => "",
        }
    }

    pub fn items(&self) -> &[Value] {
        match self {
            Self::Array(items) => items,
            _ => &[],
        }
    }

    pub fn members(&self) -> &[(String, Value)] {
        match self {
            Self::Object(members) => members,
            _ => &[],
        }
    }

    /// The member `key` of an object (`Find`).
    pub fn find(&self, key: &str) -> Option<&Value> {
        self.members().iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// Python dict assignment on an object: replaces in place or appends
    /// (`Set`). Values of other kinds are left as they are.
    pub fn set(&mut self, key: impl Into<String>, value: Value) {
        let Self::Object(members) = self else {
            return;
        };
        let key = key.into();
        match members.iter_mut().find(|(k, _)| *k == key) {
            Some((_, v)) => *v = value,
            None => members.push((key, value)),
        }
    }

    /// Appends to an array (`Push`); other kinds are left as they are.
    pub fn push(&mut self, value: Value) {
        if let Self::Array(items) = self {
            items.push(value);
        }
    }

    /// Python truthiness: None, False, 0, 0.0, "", [] and {} are falsy
    /// (`Truthy`).
    pub fn truthy(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Bool(b) => *b,
            Self::Int(digits) => digits != "0",
            Self::Double(d) => *d != 0.0,
            Self::String(s) => !s.is_empty(),
            Self::Array(items) => !items.is_empty(),
            Self::Object(members) => !members.is_empty(),
        }
    }
}

/// Builds a [`Value`] from the parser's events (`FromCore`).
#[derive(Default)]
struct Builder {
    /// Open containers, each with the key it goes under in its parent.
    open: Vec<(Option<String>, Value)>,
    key: Option<String>,
    root: Option<Value>,
}

impl Builder {
    fn put(&mut self, value: Value) {
        match self.open.last_mut() {
            Some((_, Value::Array(items))) => items.push(value),
            Some((_, object @ Value::Object(_))) => {
                object.set(self.key.take().unwrap_or_default(), value);
            }
            _ => self.root = Some(value),
        }
    }
}

impl gufo_json::Sink for Builder {
    fn event(&mut self, event: gufo_json::Event<'_>) -> Result<(), gufo_json::Stopped> {
        use gufo_json::Event;
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        match event {
            Event::Null => self.put(Value::Null),
            Event::Bool(b) => self.put(Value::Bool(b)),
            // json.loads: an integer token stays an int of any size,
            // anything with a fraction or exponent is a float.
            Event::Number(value, token) => {
                self.put(if token.iter().any(|b| matches!(b, b'.' | b'e' | b'E')) {
                    Value::Double(value)
                } else if token == b"-0" {
                    Value::Int("0".into())
                } else {
                    Value::Int(text(token))
                })
            }
            Event::String(bytes) => self.put(Value::String(text(bytes))),
            Event::Key(bytes) => self.key = Some(text(bytes)),
            Event::BeginArray => self.open.push((self.key.take(), Value::Array(Vec::new()))),
            Event::BeginObject => self.open.push((self.key.take(), Value::object())),
            Event::End => {
                let (key, value) = self.open.pop().ok_or(gufo_json::Stopped)?;
                self.key = key;
                self.put(value);
            }
        }
        Ok(())
    }
}

/// Parses `text` with Gufo's parser: strict RFC 8259, unique keys
/// (`Parse`). The error is the C++ exception's text,
/// `"JSON parse error: <reason>"`.
pub fn parse(text: &[u8]) -> Result<Value, String> {
    let mut builder = Builder::default();
    match gufo_json::parse(text, &mut builder) {
        Ok(()) => builder.root.ok_or_else(|| "JSON parser failed".into()),
        Err(gufo_json::Failure::Rejected(reason)) => Err(format!("JSON parse error: {reason}")),
        Err(gufo_json::Failure::NoMemory) => Err("std::bad_alloc".into()),
        Err(gufo_json::Failure::Stopped) => Err("JSON parser failed".into()),
    }
}

/// How a float is spelled (`FloatStyle`). Python's `repr` writes positional
/// notation for decimal exponents in [-4, 16) and a sign and two digits in
/// exponents (1e-05, 1e+20). Thinking Machines' renderer (tml-renderers)
/// writes positional notation for exponents in [-5, 16) and unpadded
/// exponents: tool declarations keep the sign of positive ones (1e+20), call
/// arguments drop it (1e20).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FloatStyle {
    #[default]
    Python,
    Tml,
    TmlUnsigned,
}

/// `DumpOptions`; the default is `json.dumps`' own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DumpOptions {
    pub sort_keys: bool,
    pub item_separator: &'static str,
    pub key_separator: &'static str,
    pub floats: FloatStyle,
}

impl Default for DumpOptions {
    fn default() -> Self {
        Self {
            sort_keys: false,
            item_separator: ", ",
            key_separator: ": ",
            floats: FloatStyle::Python,
        }
    }
}

/// A JSON string literal as `json.dumps(s, ensure_ascii=False)` writes it
/// (`QuoteString`).
pub fn quote_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    quote_to(&mut out, s);
    out
}

enum Escape {
    Named(&'static str),
    /// `\u00xx`.
    Code(u8),
}

/// How a byte is escaped, if at all.
fn escape(c: u8) -> Option<Escape> {
    Some(match c {
        b'"' => Escape::Named("\\\""),
        b'\\' => Escape::Named("\\\\"),
        b'\n' => Escape::Named("\\n"),
        b'\r' => Escape::Named("\\r"),
        b'\t' => Escape::Named("\\t"),
        0x08 => Escape::Named("\\b"),
        0x0C => Escape::Named("\\f"),
        0..0x20 => Escape::Code(c),
        _ => return None,
    })
}

fn quote_to(out: &mut String, s: &str) {
    out.push('"');
    let mut plain = 0;
    for (i, &c) in s.as_bytes().iter().enumerate() {
        let Some(e) = escape(c) else {
            continue;
        };
        // Escaped bytes are ASCII, so `plain..i` ends on a character
        // boundary.
        out.push_str(&s[plain..i]);
        match e {
            Escape::Named(e) => out.push_str(e),
            Escape::Code(c) => {
                let _ = write!(out, "\\u{c:04x}");
            }
        }
        plain = i + 1;
    }
    out.push_str(&s[plain..]);
    out.push('"');
}

/// Python `repr(float)` (`PythonFloatRepr`).
pub fn python_float_repr(d: f64) -> String {
    float_repr(d, FloatStyle::Python)
}

/// A float in `style` (`FloatRepr`): the shortest round-trip digits, laid
/// out as the style writes them.
pub fn float_repr(d: f64, style: FloatStyle) -> String {
    if d.is_nan() {
        return "nan".into();
    }
    if d.is_infinite() {
        return if d < 0.0 { "-inf" } else { "inf" }.into();
    }
    if d == 0.0 {
        return if d.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    // Shortest round-trip digits as d.ddde[-]X (C++: std::to_chars
    // scientific), then the style's layout.
    let sci = format!("{:e}", d.abs());
    let (mantissa, exponent) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp10: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(|&c| c != '.').collect();
    // The position of the decimal point relative to the digits.
    let decpt = exp10 + 1;
    let python = style == FloatStyle::Python;
    let min_positional = if python { -4 } else { -5 };
    let mut out = String::with_capacity(digits.len() + 8);
    if d < 0.0 {
        out.push('-');
    }
    if exp10 >= 16 || exp10 < min_positional {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        if python {
            let sign = if exp10 < 0 { '-' } else { '+' };
            let _ = write!(out, "e{sign}{:02}", exp10.abs());
        } else {
            let sign = if exp10 >= 0 && style == FloatStyle::Tml { "+" } else { "" };
            let _ = write!(out, "e{sign}{exp10}");
        }
    } else if decpt <= 0 {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', (-decpt) as usize));
        out.push_str(&digits);
    } else if decpt as usize >= digits.len() {
        out.push_str(&digits);
        out.extend(std::iter::repeat_n('0', decpt as usize - digits.len()));
        out.push_str(".0");
    } else {
        out.push_str(&digits[..decpt as usize]);
        out.push('.');
        out.push_str(&digits[decpt as usize..]);
    }
    out
}

/// Appends `json.dumps(v, ensure_ascii=False, ...)` to `out` (`DumpTo`).
pub fn dump_to(out: &mut String, v: &Value, o: &DumpOptions) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Int(digits) => out.push_str(digits),
        Value::Double(d) => {
            if d.is_nan() {
                out.push_str("NaN");
            } else if d.is_infinite() {
                out.push_str(if *d < 0.0 { "-Infinity" } else { "Infinity" });
            } else {
                out.push_str(&float_repr(*d, o.floats));
            }
        }
        Value::String(s) => quote_to(out, s),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(o.item_separator);
                }
                dump_to(out, item, o);
            }
            out.push(']');
        }
        Value::Object(members) => {
            out.push('{');
            let mut order: Vec<&(String, Value)> = members.iter().collect();
            if o.sort_keys {
                // Stable, by bytes (code points).
                order.sort_by(|a, b| a.0.cmp(&b.0));
            }
            for (i, (key, value)) in order.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(o.item_separator);
                }
                quote_to(out, key);
                out.push_str(o.key_separator);
                dump_to(out, value, o);
            }
            out.push('}');
        }
    }
}

/// `json.dumps(v, ensure_ascii=False, ...)` (`Dump`).
pub fn dump(v: &Value, options: &DumpOptions) -> String {
    let mut out = String::new();
    dump_to(&mut out, v, options);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_python_numbers() {
        let v = parse(br#"{"a":12345678901234567890123,"b":-0,"c":1.0,"d":1e2,"e":-0.0}"#)
            .expect("valid");
        assert_eq!(v.find("a"), Some(&Value::Int("12345678901234567890123".into())));
        assert_eq!(v.find("b"), Some(&Value::Int("0".into())));
        assert_eq!(v.find("c"), Some(&Value::Double(1.0)));
        assert_eq!(v.find("d"), Some(&Value::Double(100.0)));
        assert_eq!(
            dump(&v, &DumpOptions::default()),
            r#"{"a": 12345678901234567890123, "b": 0, "c": 1.0, "d": 100.0, "e": -0.0}"#
        );
        assert_eq!(parse(b"[1,]"), Err("JSON parse error: bad number".into()));
        assert_eq!(
            parse(br#"{"a":1,"a":2}"#),
            Err("JSON parse error: duplicate object key".into())
        );
    }

    #[test]
    fn writes_python_text() {
        let v = parse(r#"{"b":[1,{"z":null,"y":true}],"a":"é\u0001\"\\\n"}"#.as_bytes())
            .expect("valid");
        let sorted = DumpOptions { sort_keys: true, ..DumpOptions::default() };
        assert_eq!(
            dump(&v, &sorted),
            r#"{"a": "é\u0001\"\\\n", "b": [1, {"y": true, "z": null}]}"#
        );
        assert!(!Value::Int("0".into()).truthy() && Value::Int("-1".into()).truthy());
        assert!(!Value::Double(-0.0).truthy() && Value::Double(f64::NAN).truthy());
    }
}
