//! Incremental constraints on a single primitive
//! (`src/core/json_schema_lexeme.cpp`): bounded whitespace, numbers under
//! bounds and `multipleOf`, and strings under lengths, patterns and formats.
//! A complete value can also be a prefix (e.g. `1` of `1.5`); the grammar
//! keeps both continuations. The state is request-local bytes, compared and
//! ordered like the C++ `std::string`.

use std::sync::{Arc, OnceLock};

use super::SchemaError;
use super::regex::{DEAD, JsonSchemaRegex};
use crate::json::{self, Value};

/// Bytes a lexeme state keeps inline.
const INLINE: usize = 22;

/// A lexeme's request-local bytes, compared, ordered and hashed as bytes.
/// Up to 22 bytes live inline, like a `std::string` in its small buffer,
/// so copying a whitespace count, a short number or a string's DFA state
/// allocates nothing.
#[derive(Clone)]
pub(crate) enum LexemeState {
    Inline { len: u8, bytes: [u8; INLINE] },
    Heap(Vec<u8>),
}

impl Default for LexemeState {
    fn default() -> Self {
        Self::Inline { len: 0, bytes: [0; INLINE] }
    }
}

impl From<&[u8]> for LexemeState {
    fn from(value: &[u8]) -> Self {
        if value.len() > INLINE {
            return Self::Heap(value.to_vec());
        }
        let mut bytes = [0; INLINE];
        bytes[..value.len()].copy_from_slice(value);
        Self::Inline { len: value.len() as u8, bytes }
    }
}

impl LexemeState {
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { len, bytes } => &bytes[..usize::from(*len)],
            Self::Heap(bytes) => bytes,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    fn set(&mut self, value: &[u8]) {
        *self = Self::from(value);
    }

    fn push(&mut self, byte: u8) {
        match self {
            Self::Inline { len, bytes } if usize::from(*len) < INLINE => {
                bytes[usize::from(*len)] = byte;
                *len += 1;
            }
            Self::Inline { len, bytes } => {
                let mut heap = Vec::with_capacity(2 * INLINE);
                heap.extend_from_slice(&bytes[..usize::from(*len)]);
                heap.push(byte);
                *self = Self::Heap(heap);
            }
            Self::Heap(bytes) => bytes.push(byte),
        }
    }
}

impl PartialEq for LexemeState {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for LexemeState {}

impl PartialOrd for LexemeState {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for LexemeState {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_slice().cmp(other.as_slice())
    }
}

impl std::hash::Hash for LexemeState {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

impl std::fmt::Debug for LexemeState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

/// A byte's effect on a lexeme (`JsonSchemaLexeme::Match`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Match {
    pub(crate) prefix: bool,
    pub(crate) complete: bool,
}

impl Match {
    const REJECT: Self = Self { prefix: false, complete: false };

    fn new(prefix: bool, complete: bool) -> Self {
        Self { prefix, complete }
    }
}

fn invalid(reason: &str) -> SchemaError {
    SchemaError::invalid(reason)
}

/// A schema keyword's value as gufo-json-schema reads it
/// (`JsonSchemaKeywords`): a number, with its canonical spelling when it is
/// finite and the reader needs it, a string's text, or another kind.
enum Keyword<'a> {
    Absent,
    Number(f64, String),
    String(&'a str),
    Other,
}

impl<'a> Keyword<'a> {
    fn of(value: Option<&'a Value>, encode_numbers: bool) -> Result<Self, SchemaError> {
        Ok(match value {
            None => Self::Absent,
            Some(value) if value.is_number() => {
                let number = value.as_double(0.0);
                let text =
                    if encode_numbers && number.is_finite() { dump(value)? } else { String::new() };
                Self::Number(number, text)
            }
            Some(value) if value.is_string() => Self::String(value.str()),
            Some(_) => Self::Other,
        })
    }

    fn value(&self) -> gufo_json_schema::Value<'_> {
        match self {
            Self::Absent => gufo_json_schema::Value::Absent,
            Self::Number(value, text) => {
                gufo_json_schema::Value::Number { value: *value, text: text.as_bytes() }
            }
            Self::String(text) => gufo_json_schema::Value::String(text.as_bytes()),
            Self::Other => gufo_json_schema::Value::Other,
        }
    }
}

/// The values of `keys` in `schema`, in order; numbers without their
/// spelling unless `encode_numbers` (string lengths need only the value).
fn keywords<'a, const N: usize>(
    schema: &'a Value,
    keys: &[&str; N],
    encode_numbers: bool,
) -> Result<Vec<Keyword<'a>>, SchemaError> {
    keys.iter().map(|key| Keyword::of(schema.find(key), encode_numbers)).collect()
}

/// Bounded whitespace between tokens (`WhitespaceLexeme`): at most 32 bytes
/// of formatting, never inside a JSON string. Every JSON value still has an
/// admitted (compact) serialization.
fn whitespace_advance(state: &mut LexemeState, byte: u8) -> Match {
    let count = state.as_slice().first().copied().unwrap_or(0);
    if count >= 32 || !matches!(byte, b' ' | b'\t' | b'\r' | b'\n') {
        return Match::REJECT;
    }
    state.set(&[count + 1]);
    Match::new(count + 1 < 32, true)
}

/// llama.cpp's integral and decimal parts: at most 16 digits each, so a
/// number cannot grow until the token limit (`kMaxJsonNumberDigits`).
pub(crate) const MAX_JSON_NUMBER_DIGITS: usize = 16;

/// A number under bounds and `multipleOf` (`NumberLexeme`); the state is the
/// number's text. gufo-json-schema checks it exactly: the bounds and
/// `multipleOf` are decimal, never floating point, so 0.3 is a multiple of
/// 0.1.
#[derive(Debug)]
pub(crate) struct NumberLexeme(gufo_json_schema::Number);

impl NumberLexeme {
    fn new(schema: &Value, integer: bool) -> Result<Self, SchemaError> {
        let keywords = keywords(schema, &gufo_json_schema::NUMBER_KEYWORDS, true)?;
        let values = std::array::from_fn(|i| keywords[i].value());
        let number =
            gufo_json_schema::Number::new(&values, integer, MAX_JSON_NUMBER_DIGITS as i64)?;
        Ok(Self(number))
    }

    fn accept_value(&self, value: &Value) -> Result<bool, SchemaError> {
        if !value.is_number() {
            return Ok(false);
        }
        Ok(self.0.accept(dump(value)?.as_bytes())?)
    }

    fn check(&self, bytes: &[u8]) -> Match {
        let found = self.0.check(bytes);
        Match::new(found.prefix, found.complete)
    }
}

/// A string lexeme's decoding phase.
mod phase {
    pub(super) const BODY: u32 = 0;
    pub(super) const ESCAPE: u32 = 1;
    pub(super) const HEX: u32 = 2;
    pub(super) const LOW_SLASH: u32 = 3;
    pub(super) const LOW_U: u32 = 4;
    pub(super) const LOW_HEX: u32 = 5;
    pub(super) const UTF8: u32 = 6;
}

// Fields of the canonical request-local string state. Completed characters
// do not keep their spelling, so literal and escaped Unicode share cached
// vocabulary transitions.
const DFA: usize = 0;
const COUNT: usize = 1;
const VALUE: usize = 2;
const EXTRA: usize = 3;
const MODE: usize = 4;
const STATE_BYTES: usize = 20;

type StringState = [u32; 5];

fn decode_state(encoded: &[u8]) -> Option<StringState> {
    if encoded.len() != STATE_BYTES {
        return None;
    }
    let mut state = [0u32; 5];
    for (field, bytes) in state.iter_mut().zip(encoded.as_chunks::<4>().0) {
        *field = u32::from_le_bytes(*bytes);
    }
    Some(state)
}

fn encode_state(state: &StringState, encoded: &mut LexemeState) {
    let mut bytes = [0u8; STATE_BYTES];
    for (field, out) in state.iter().zip(bytes.as_chunks_mut::<4>().0) {
        *out = field.to_le_bytes();
    }
    encoded.set(&bytes);
}

/// A string under lengths, patterns and formats (`StringLexeme`), counting
/// Unicode scalars.
#[derive(Debug)]
pub(crate) struct StringLexeme {
    minimum: u32,
    maximum: u32,
    /// The regex's [`JsonSchemaRegex::maximum_suffix`].
    maximum_suffix: u32,
    scalar_only: bool,
    regex: Arc<JsonSchemaRegex>,
}

impl StringLexeme {
    /// With `cache`, the DFA of the patterns and bound the cache holds is
    /// reused, and a newly compiled one replaces it.
    fn new(schema: &Value, cache: Option<&mut JsonSchemaRegexCache>) -> Result<Self, SchemaError> {
        // Lengths, pattern and format, checked by gufo-json-schema. Formats
        // follow JSON Schema's RFC-backed string formats. The grammar
        // validates decoded strings, so an escaped character has exactly the
        // same meaning as its UTF-8 spelling.
        let keywords = keywords(schema, &gufo_json_schema::STRING_KEYWORDS, false)?;
        let values = std::array::from_fn(|i| keywords[i].value());
        let gufo_json_schema::StringPlan { minimum, maximum, patterns } =
            gufo_json_schema::string_plan(&values)?;
        let patterns: Vec<&[u8]> = patterns.iter().flatten().map(|p| p.as_ref()).collect();
        let scalar_only = patterns.is_empty();
        let regex = if scalar_only {
            static UNCONSTRAINED: OnceLock<Result<Arc<JsonSchemaRegex>, SchemaError>> =
                OnceLock::new();
            UNCONSTRAINED.get_or_init(|| JsonSchemaRegex::compile(&[], u32::MAX)).clone()?
        } else if let Some(regex) = cache.as_deref().and_then(|c| c.find(&patterns, maximum)) {
            regex
        } else {
            let regex = JsonSchemaRegex::compile(&patterns, maximum)?;
            if let Some(cache) = cache {
                cache.last = Some(CachedRegex {
                    patterns: patterns.iter().map(|p| p.to_vec()).collect(),
                    maximum,
                    regex: regex.clone(),
                });
            }
            regex
        };
        let maximum_suffix = regex.maximum_suffix();
        if !regex.can_finish(regex.start(), minimum, maximum) {
            return Err(SchemaError::empty(
                "JSON Schema: string predicates and lengths have no matching value",
            ));
        }
        Ok(Self { minimum, maximum, maximum_suffix, scalar_only, regex })
    }

    /// Makes the count part of a mask cache key canonical
    /// (`CanonicalMaskState`); the request keeps its true count.
    fn canonical_mask_state(&self, encoded: &mut LexemeState, token_bytes: usize) {
        let Some(mut state) = decode_state(encoded.as_slice()) else {
            return;
        };
        self.canonicalize(&mut state, token_bytes);
        encode_state(&state, encoded);
    }

    /// [`StringLexeme::canonical_mask_state`] of a decoded state
    /// (`Canonicalize`).
    fn canonicalize(&self, state: &mut StringState, token_bytes: usize) {
        // A token can complete at most one Unicode character per byte. If
        // even its longest accepting suffix fits, the upper bound cannot
        // affect its mask.
        let window = token_bytes as u64 + u64::from(self.maximum_suffix);
        let count = state[COUNT];
        if self.scalar_only && count < self.minimum && (self.minimum - count) as usize > token_bytes
        {
            // No vocabulary token can reach the minimum or close this string
            // yet. With no pattern, every valid Unicode continuation can
            // still finish.
            state[COUNT] = 0;
        } else if count >= self.minimum && u64::from(self.maximum - count) >= window {
            state[COUNT] = self.minimum;
        }
    }

    fn check(&self, bytes: &[u8]) -> Match {
        let mut state = LexemeState::default();
        let mut result = Match::new(true, false);
        for &byte in bytes {
            if !result.prefix {
                return Match::REJECT;
            }
            result = self.advance(&mut state, byte);
        }
        result
    }

    fn advance(&self, encoded: &mut LexemeState, byte: u8) -> Match {
        if encoded.is_empty() {
            if byte != b'"' {
                return Match::REJECT;
            }
            encode_state(&self.start(), encoded);
            return Match::new(true, false);
        }
        let Some(mut state) = decode_state(encoded.as_slice()) else {
            return Match::REJECT;
        };
        let result = self.advance_state(&mut state, byte);
        if result.prefix {
            encode_state(&state, encoded);
        }
        result
    }

    /// The state after the opening quote (`Start`).
    fn start(&self) -> StringState {
        let mut state = [0; 5];
        state[DFA] = self.regex.start();
        state
    }

    /// Whether a closing quote may end the string here (`CanClose`).
    fn can_close(&self, state: &StringState) -> bool {
        state[MODE] == phase::BODY
            && state[COUNT] >= self.minimum
            && self.regex.accepting(state[DFA])
    }

    /// Advances a string state past its opening quote by `byte`
    /// (`AdvanceState`); a rejected byte leaves the state unspecified.
    fn advance_state(&self, state: &mut StringState, byte: u8) -> Match {
        match state[MODE] {
            phase::BODY => {
                if byte == b'"' {
                    return Match::new(
                        false,
                        state[COUNT] >= self.minimum && self.regex.accepting(state[DFA]),
                    );
                }
                if byte == b'\\' {
                    state[MODE] = phase::ESCAPE;
                } else if byte < 0x20 {
                    return Match::REJECT;
                } else if byte < 0x80 {
                    if !self.character(state, u32::from(byte)) {
                        return Match::REJECT;
                    }
                } else {
                    let width: u32 = match byte {
                        0xc2..=0xdf => 2,
                        0xe0..=0xef => 3,
                        0xf0..=0xf4 => 4,
                        _ => return Match::REJECT,
                    };
                    state[MODE] = phase::UTF8;
                    if self.scalar_only {
                        let low: u32 = match byte {
                            0xe0 => 0xa0,
                            0xf0 => 0x90,
                            _ => 0x80,
                        };
                        let high: u32 = match byte {
                            0xed => 0x9f,
                            0xf4 => 0x8f,
                            _ => 0xbf,
                        };
                        state[VALUE] = (low << 8) | high;
                        state[EXTRA] = width - 1;
                    } else {
                        state[VALUE] = u32::from(byte) & ((1 << (7 - width)) - 1);
                        state[EXTRA] = (width << 8) | (width - 1);
                    }
                }
            }
            phase::ESCAPE => {
                if byte == b'u' {
                    state[MODE] = phase::HEX;
                    state[EXTRA] = 4;
                } else {
                    let Some(index) = b"\"\\/bfnrt".iter().position(|&b| b == byte) else {
                        return Match::REJECT;
                    };
                    const VALUES: [u8; 8] = [b'"', b'\\', b'/', 0x08, 0x0c, b'\n', b'\r', b'\t'];
                    if !self.character(state, u32::from(VALUES[index])) {
                        return Match::REJECT;
                    }
                }
            }
            phase::LOW_SLASH => {
                if byte != b'\\' {
                    return Match::REJECT;
                }
                state[MODE] = phase::LOW_U;
            }
            phase::LOW_U => {
                if byte != b'u' {
                    return Match::REJECT;
                }
                state[MODE] = phase::LOW_HEX;
                state[EXTRA] = (state[VALUE] << 8) | 4;
                state[VALUE] = 0;
            }
            phase::HEX | phase::LOW_HEX => {
                let Some(digit) = char::from(byte).to_digit(16) else {
                    return Match::REJECT;
                };
                if self.scalar_only {
                    let remaining = state[EXTRA] & 0xff;
                    if state[MODE] == phase::LOW_HEX {
                        if (remaining == 4 && digit != 13) || (remaining == 3 && digit < 12) {
                            return Match::REJECT;
                        }
                    } else if remaining == 4 {
                        state[VALUE] = u32::from(digit == 13);
                    } else if remaining == 3 && state[VALUE] == 1 {
                        if digit >= 12 {
                            return Match::REJECT;
                        }
                        state[VALUE] = if digit >= 8 { 2 } else { 0 };
                    }
                    state[EXTRA] -= 1;
                    if state[EXTRA] & 0xff == 0 {
                        if state[MODE] == phase::HEX && state[VALUE] == 2 {
                            state[VALUE] = 0xd800;
                            state[MODE] = phase::LOW_SLASH;
                        } else if !self.character(state, 0) {
                            return Match::REJECT;
                        }
                    }
                } else {
                    state[VALUE] = (state[VALUE] << 4) | digit;
                    state[EXTRA] -= 1;
                    if state[EXTRA] & 0xff == 0 {
                        let mut code_point = state[VALUE];
                        if state[MODE] == phase::LOW_HEX {
                            if !(0xdc00..=0xdfff).contains(&code_point) {
                                return Match::REJECT;
                            }
                            code_point =
                                0x10000 + ((state[EXTRA] >> 8) - 0xd800) * 1024 + code_point
                                    - 0xdc00;
                        } else if (0xd800..=0xdbff).contains(&code_point) {
                            state[MODE] = phase::LOW_SLASH;
                            state[EXTRA] = 0;
                            return self.keep(state);
                        }
                        if !self.character(state, code_point) {
                            return Match::REJECT;
                        }
                    }
                }
            }
            phase::UTF8 => {
                if self.scalar_only {
                    if u32::from(byte) < (state[VALUE] >> 8)
                        || u32::from(byte) > (state[VALUE] & 0xff)
                    {
                        return Match::REJECT;
                    }
                    state[EXTRA] -= 1;
                    if state[EXTRA] == 0 {
                        if !self.character(state, 0) {
                            return Match::REJECT;
                        }
                    } else {
                        state[VALUE] = (0x80 << 8) | 0xbf;
                    }
                } else {
                    if !(0x80..=0xbf).contains(&byte) {
                        return Match::REJECT;
                    }
                    state[VALUE] = (state[VALUE] << 6) | u32::from(byte & 0x3f);
                    state[EXTRA] -= 1;
                    if state[EXTRA] & 0xff == 0 {
                        let width = state[EXTRA] >> 8;
                        let minimum = match width {
                            2 => 0x80,
                            3 => 0x800,
                            _ => 0x10000,
                        };
                        let value = state[VALUE];
                        if value < minimum || !self.character(state, value) {
                            return Match::REJECT;
                        }
                    }
                }
            }
            _ => return Match::REJECT,
        }
        self.keep(state)
    }

    /// Keeps a state that still has a completing continuation.
    fn keep(&self, state: &StringState) -> Match {
        if state[MODE] != phase::BODY && !self.pending(state) {
            return Match::REJECT;
        }
        Match::new(true, false)
    }

    fn remaining_minimum(&self, count: u32) -> u32 {
        self.minimum.saturating_sub(count)
    }

    /// Appends a completed character (`Character`).
    fn character(&self, state: &mut StringState, code_point: u32) -> bool {
        if state[COUNT] == self.maximum
            || code_point > 0x10ffff
            || (0xd800..=0xdfff).contains(&code_point)
        {
            return false;
        }
        let count = state[COUNT] + 1;
        if !self.scalar_only {
            let next = self.regex.advance(state[DFA], code_point);
            // Every live transition can finish within `maximum_suffix` code
            // points.
            let remaining = self.maximum - count;
            if next == DEAD
                || ((count < self.minimum || remaining < self.maximum_suffix)
                    && !self.regex.can_finish(next, self.remaining_minimum(count), remaining))
            {
                return false;
            }
            state[DFA] = next;
        }
        state[COUNT] = if self.maximum == u32::MAX { count.min(self.minimum) } else { count };
        state[VALUE] = 0;
        state[EXTRA] = 0;
        state[MODE] = phase::BODY;
        true
    }

    fn range(&self, state: &StringState, first: u32, last: u32) -> bool {
        if first > last || state[COUNT] == self.maximum {
            return false;
        }
        let count = state[COUNT] + 1;
        self.regex.can_advance(
            state[DFA],
            first,
            last,
            self.remaining_minimum(count),
            self.maximum - count,
        )
    }

    /// Whether an unfinished character can still complete (`Pending`).
    fn pending(&self, state: &StringState) -> bool {
        if self.scalar_only {
            return state[COUNT] < self.maximum;
        }
        if state[MODE] == phase::ESCAPE {
            return self.range(state, 0, 0x10ffff);
        }
        if state[MODE] == phase::UTF8 {
            let shift = 6 * (state[EXTRA] & 0xff);
            let width = state[EXTRA] >> 8;
            let minimum = match width {
                2 => 0x80,
                3 => 0x800,
                _ => 0x10000,
            };
            return self.range(
                state,
                minimum.max(state[VALUE] << shift),
                0x10ffff.min(((state[VALUE] + 1) << shift) - 1),
            );
        }
        if state[MODE] == phase::LOW_SLASH || state[MODE] == phase::LOW_U {
            let first = 0x10000 + (state[VALUE] - 0xd800) * 1024;
            return self.range(state, first, first + 1023);
        }
        let shift = 4 * (state[EXTRA] & 0xff);
        let first = state[VALUE] << shift;
        let last = ((state[VALUE] + 1) << shift) - 1;
        if state[MODE] == phase::LOW_HEX {
            let (low, high) = (first.max(0xdc00), last.min(0xdfff));
            if low > high {
                return false;
            }
            let base = 0x10000 + ((state[EXTRA] >> 8) - 0xd800) * 1024;
            return self.range(state, base + low - 0xdc00, base + high - 0xdc00);
        }
        if first <= 0xd7ff && self.range(state, first, last.min(0xd7ff)) {
            return true;
        }
        if last >= 0xe000 && self.range(state, first.max(0xe000), last) {
            return true;
        }
        if first <= 0xdbff && last >= 0xd800 {
            return self.range(
                state,
                0x10000 + (first.max(0xd800) - 0xd800) * 1024,
                0x10000 + (last.min(0xdbff) - 0xd800 + 1) * 1024 - 1,
            );
        }
        false
    }
}

/// A native tool argument (`RawStringLexeme`): raw UTF-8, not a JSON string
/// literal. The string predicate checks it with its escaped bytes, quotes
/// and backslashes are literal data, and the enclosing grammar supplies the
/// parameter delimiter, which the text never contains. The state is the
/// delimiter prefix matched so far, then the inner string state.
#[derive(Debug)]
pub(crate) struct RawStringLexeme {
    string: StringLexeme,
    delimiter: Vec<u8>,
    /// The delimiter's failure function: the longest proper prefix of its
    /// first `i + 1` bytes that is also their suffix.
    failure: Vec<usize>,
    /// Whether the value may end with `i` delimiter bytes already matched:
    /// the first delimiter must begin after the value, not inside a trailing
    /// prefix of it.
    can_close: Vec<bool>,
}

impl RawStringLexeme {
    fn new(string: StringLexeme, delimiter: &str) -> Self {
        let delimiter = delimiter.as_bytes().to_vec();
        let mut lexeme = Self {
            string,
            failure: vec![0; delimiter.len()],
            can_close: vec![true; delimiter.len()],
            delimiter,
        };
        for i in 1..lexeme.delimiter.len() {
            lexeme.failure[i] =
                lexeme.advance_delimiter(lexeme.failure[i - 1], lexeme.delimiter[i]);
            let mut suffix = lexeme.delimiter[..i].to_vec();
            suffix.extend_from_slice(&lexeme.delimiter);
            lexeme.can_close[i] = suffix
                .windows(lexeme.delimiter.len())
                .position(|window| window == lexeme.delimiter.as_slice())
                == Some(i);
        }
        lexeme
    }

    /// Bytes of the matched delimiter count in the state (`MatchBytes`):
    /// one for the usual short grammar tags, a whole `usize` for delimiters
    /// longer than 256 bytes, whose count no longer fits a byte (Gufo #1882).
    fn match_bytes(&self) -> usize {
        if self.delimiter.len() <= 256 { 1 } else { std::mem::size_of::<usize>() }
    }

    /// The matched count and the inner state's bytes of a non-empty state
    /// (`LoadMatched`).
    fn split_matched<'s>(&self, encoded: &'s [u8]) -> Option<(usize, &'s [u8])> {
        let (matched, inner) = encoded.split_at_checked(self.match_bytes())?;
        let matched = match *matched {
            [byte] => usize::from(byte),
            _ => usize::from_ne_bytes(matched.try_into().ok()?),
        };
        Some((matched, inner))
    }

    /// Stores `matched` and `state` (`StoreMatched`).
    fn store(&self, encoded: &mut LexemeState, matched: usize, state: &StringState) {
        if self.match_bytes() == 1 {
            store(encoded, &[matched as u8], state);
        } else {
            store(encoded, &matched.to_ne_bytes(), state);
        }
    }

    /// The delimiter bytes matched after `matched` of them and `byte`
    /// (`AdvanceDelimiter`).
    fn advance_delimiter(&self, mut matched: usize, byte: u8) -> usize {
        while matched != 0 && self.delimiter[matched] != byte {
            matched = self.failure[matched - 1];
        }
        matched + usize::from(self.delimiter[matched] == byte)
    }

    fn canonical_mask_state(&self, encoded: &mut LexemeState, token_bytes: usize) {
        let Some((matched, inner)) = self.split_matched(encoded.as_slice()) else {
            return;
        };
        let Some(mut state) = decode_state(inner) else {
            return;
        };
        self.string.canonicalize(&mut state, token_bytes);
        self.store(encoded, matched, &state);
    }

    fn check(&self, bytes: &[u8]) -> Match {
        let mut state = LexemeState::default();
        let mut result = Match::new(true, self.string.can_close(&self.string.start()));
        for &byte in bytes {
            result = self.advance(&mut state, byte);
            if !result.prefix {
                break;
            }
        }
        result
    }

    fn advance(&self, encoded: &mut LexemeState, byte: u8) -> Match {
        if self.delimiter.is_empty() {
            return Match::REJECT;
        }
        let (matched, state) = if encoded.is_empty() {
            (0, Some(self.string.start()))
        } else {
            match self.split_matched(encoded.as_slice()) {
                Some((matched, inner)) => (matched, decode_state(inner)),
                None => return Match::REJECT,
            }
        };
        let matched = self.advance_delimiter(matched, byte);
        if matched == self.delimiter.len() {
            return Match::REJECT;
        }
        let Some(mut state) = state else {
            return Match::REJECT;
        };
        let result = if byte == b'"' || byte == b'\\' {
            let escape = self.string.advance_state(&mut state, b'\\');
            if escape.prefix { self.string.advance_state(&mut state, byte) } else { escape }
        } else if byte < 0x20 {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            let mut result = Match::REJECT;
            for part in
                [b'\\', b'u', b'0', b'0', HEX[usize::from(byte >> 4)], HEX[usize::from(byte & 15)]]
            {
                result = self.string.advance_state(&mut state, part);
                if !result.prefix {
                    return Match::REJECT;
                }
            }
            result
        } else {
            self.string.advance_state(&mut state, byte)
        };
        if !result.prefix {
            return Match::REJECT;
        }
        self.store(encoded, matched, &state);
        // The first delimiter must begin after the value, not inside a
        // trailing prefix. A value ending in a partial closer must not admit
        // two closers.
        Match::new(true, self.can_close[matched] && self.string.can_close(&state))
    }
}

/// A raw string state: the delimiter bytes matched (`matched`, encoded),
/// then the inner string state.
fn store(encoded: &mut LexemeState, matched: &[u8], state: &StringState) {
    let mut bytes = [0u8; std::mem::size_of::<usize>() + STATE_BYTES];
    let length = matched.len() + STATE_BYTES;
    bytes[..matched.len()].copy_from_slice(matched);
    for (field, out) in state.iter().zip(bytes[matched.len()..length].as_chunks_mut::<4>().0) {
        *out = field.to_le_bytes();
    }
    encoded.set(&bytes[..length]);
}

/// Where native reasoning may end (`JsonSchemaLexeme::ReasoningEnd`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReasoningEnd {
    /// At the reasoning close.
    Explicit,
    /// At a complete native call header.
    Tool,
    /// Not at all: a natural stop may end it.
    Unfinished,
}

/// The scan state of native reasoning: marker prefixes and Markdown quoting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Scan {
    explicit_prefix: u32,
    tool_prefix: u32,
    inline_quote: u32,
    fence: u32,
    run: u32,
    run_char: u32,
    run_at_start: u32,
    fence_char: u32,
    nonblank: u32,
    closing_fence: u32,
}

impl Scan {
    const BYTES: usize = 40;

    fn decode(state: &LexemeState) -> Self {
        let bytes = state.as_slice();
        if bytes.len() != Self::BYTES {
            return Self::default();
        }
        let word = |i: usize| {
            let mut word = [0; 4];
            word.copy_from_slice(&bytes[4 * i..4 * i + 4]);
            u32::from_le_bytes(word)
        };
        Self {
            explicit_prefix: word(0),
            tool_prefix: word(1),
            inline_quote: word(2),
            fence: word(3),
            run: word(4),
            run_char: word(5),
            run_at_start: word(6),
            fence_char: word(7),
            nonblank: word(8),
            closing_fence: word(9),
        }
    }

    fn encode(&self, state: &mut LexemeState) {
        if *self == Self::default() {
            state.clear();
            return;
        }
        let mut bytes = [0; Self::BYTES];
        for (i, word) in [
            self.explicit_prefix,
            self.tool_prefix,
            self.inline_quote,
            self.fence,
            self.run,
            self.run_char,
            self.run_at_start,
            self.fence_char,
            self.nonblank,
            self.closing_fence,
        ]
        .into_iter()
        .enumerate()
        {
            bytes[4 * i..4 * i + 4].copy_from_slice(&word.to_le_bytes());
        }
        state.set(&bytes);
    }
}

/// Native reasoning before a call (`ReasoningLexeme`):
/// a native call can start before the reasoning close. Literal marker
/// mentions and Markdown code stay quoted; a complete native function header
/// starts constrained tool decoding. Only a small scan state belongs to each
/// speculative branch.
#[derive(Debug)]
pub(crate) struct ReasoningLexeme {
    tool_prefix: Vec<u8>,
    close: Vec<u8>,
    end: ReasoningEnd,
    /// The KMP failure functions of `tool_prefix` and `close`, so
    /// overlapping marker prefixes survive.
    tool_failure: Vec<u32>,
    close_failure: Vec<u32>,
}

/// Knuth-Morris-Pratt failure links of `marker` (`Failure`).
fn failure(marker: &[u8]) -> Vec<u32> {
    let mut failure = vec![0u32; marker.len()];
    let mut matched = 0usize;
    for i in 1..marker.len() {
        while matched != 0 && marker[i] != marker[matched] {
            matched = failure[matched - 1] as usize;
        }
        if marker[i] == marker[matched] {
            matched += 1;
        }
        failure[i] = matched as u32;
    }
    failure
}

impl ReasoningLexeme {
    fn new(tool_prefix: &str, end: ReasoningEnd, close: &str) -> Self {
        Self {
            tool_prefix: tool_prefix.as_bytes().to_vec(),
            close: close.as_bytes().to_vec(),
            end,
            tool_failure: failure(tool_prefix.as_bytes()),
            close_failure: failure(close.as_bytes()),
        }
    }

    /// Whether neither terminator has a pending prefix: any nonempty token
    /// without '<' is then admissible (`PlainReasoning`).
    fn plain(&self, encoded: &LexemeState) -> bool {
        let state = Scan::decode(encoded);
        state.explicit_prefix == 0 && state.tool_prefix == 0
    }

    fn check(&self, bytes: &[u8]) -> Match {
        let mut state = LexemeState::default();
        let mut result = Match::new(true, self.end == ReasoningEnd::Unfinished);
        for &byte in bytes {
            result = self.advance(&mut state, byte);
            if !result.prefix {
                break;
            }
        }
        result
    }

    fn advance(&self, encoded: &mut LexemeState, byte: u8) -> Match {
        let mut state = Scan::decode(encoded);
        let line_start = state.nonblank == 0;
        if !matches!(byte, b' ' | b'\t' | b'\r' | b'\n') {
            state.nonblank = 1;
        }
        if state.run != 0 && u32::from(byte) != state.run_char {
            if state.fence != 0 {
                if state.run_char == state.fence_char
                    && state.run >= state.fence
                    && state.run_at_start != 0
                {
                    state.closing_fence = 1;
                }
            } else if state.inline_quote == 0 && state.run >= 3 && state.run_at_start != 0 {
                state.fence = state.run;
                state.fence_char = state.run_char;
            } else if state.run_char == u32::from(b'`') {
                if state.inline_quote == 0 {
                    state.inline_quote = state.run;
                } else if state.run == state.inline_quote {
                    state.inline_quote = 0;
                }
            }
            state.run = 0;
            state.run_char = 0;
            state.run_at_start = 0;
        }
        if byte == b'`' || byte == b'~' {
            if state.run == 0 {
                state.run_char = u32::from(byte);
                state.run_at_start = u32::from(line_start);
            }
            state.run = state.run.saturating_add(1);
        } else if byte == b'\n' {
            if state.fence != 0 && state.closing_fence != 0 {
                state.fence = 0;
                state.fence_char = 0;
            }
            if state.inline_quote != 0 && state.nonblank == 0 {
                state.inline_quote = 0;
            }
            state.closing_fence = 0;
            state.nonblank = 0;
        } else if !matches!(byte, b' ' | b'\t' | b'\r') {
            // A closing run glued to markup (```<tool_call>) ends the block,
            // as generation parsing's quote tracker reads it.
            if byte == b'<' && state.fence != 0 && state.closing_fence != 0 {
                state.fence = 0;
                state.fence_char = 0;
            }
            state.closing_fence = 0;
        }
        // Overlapping marker prefixes, without allocating per byte.
        let step = |prefix: u32, marker: &[u8], failure: &[u32]| -> u32 {
            let mut prefix = prefix as usize;
            while prefix != 0 && byte != marker[prefix] {
                prefix = failure[prefix - 1] as usize;
            }
            if byte == marker[prefix] { prefix as u32 + 1 } else { 0 }
        };
        state.explicit_prefix = step(state.explicit_prefix, &self.close, &self.close_failure);
        state.tool_prefix = if state.inline_quote != 0 || state.fence != 0 {
            0
        } else {
            step(state.tool_prefix, &self.tool_prefix, &self.tool_failure)
        };
        if state.explicit_prefix as usize == self.close.len() {
            return Match::new(false, self.end == ReasoningEnd::Explicit);
        }
        if state.tool_prefix as usize == self.tool_prefix.len() {
            return Match::new(false, self.end == ReasoningEnd::Tool);
        }
        state.encode(encoded);
        Match::new(true, self.end == ReasoningEnd::Unfinished)
    }
}

/// The last string pattern DFA compiled (`JsonSchemaRegexCache`): one
/// immutable DFA shared by a schema compiler and its temporary probes, and
/// by the compilers of one tool's parameters, while consecutive strings
/// constrain the same patterns under the same bound.
#[derive(Debug, Default)]
pub(crate) struct JsonSchemaRegexCache {
    last: Option<CachedRegex>,
}

#[derive(Debug)]
struct CachedRegex {
    patterns: Vec<Vec<u8>>,
    maximum: u32,
    regex: Arc<JsonSchemaRegex>,
}

impl JsonSchemaRegexCache {
    fn find(&self, patterns: &[&[u8]], maximum: u32) -> Option<Arc<JsonSchemaRegex>> {
        self.last
            .as_ref()
            .filter(|last| {
                last.maximum == maximum
                    && last.patterns.len() == patterns.len()
                    && last.patterns.iter().zip(patterns).all(|(a, b)| a.as_slice() == *b)
            })
            .map(|last| last.regex.clone())
    }

    /// A string under `schema`'s lengths, patterns and format
    /// (`JsonSchemaLexeme::String`), its DFA through this cache.
    pub(crate) fn string(&mut self, schema: &Value) -> Result<Arc<JsonSchemaLexeme>, SchemaError> {
        Ok(Arc::new(JsonSchemaLexeme::String(StringLexeme::new(schema, Some(self))?)))
    }

    /// [`JsonSchemaLexeme::raw_string`] through this cache.
    pub(crate) fn raw_string(
        &mut self,
        schema: &Value,
        delimiter: &str,
    ) -> Result<Arc<JsonSchemaLexeme>, SchemaError> {
        let string = StringLexeme::new(schema, Some(self))?;
        Ok(Arc::new(JsonSchemaLexeme::RawString(RawStringLexeme::new(string, delimiter))))
    }
}

/// A primitive's incremental constraint (`JsonSchemaLexeme`).
#[derive(Debug)]
pub(crate) enum JsonSchemaLexeme {
    Whitespace,
    Number(NumberLexeme),
    String(StringLexeme),
    RawString(RawStringLexeme),
    Reasoning(ReasoningLexeme),
}

impl JsonSchemaLexeme {
    /// The shared whitespace lexeme (`JsonSchemaLexeme::Whitespace`).
    pub(crate) fn whitespace() -> Arc<Self> {
        static WHITESPACE: OnceLock<Arc<JsonSchemaLexeme>> = OnceLock::new();
        WHITESPACE.get_or_init(|| Arc::new(Self::Whitespace)).clone()
    }

    pub(crate) fn number(schema: &Value, integer: bool) -> Result<Arc<Self>, SchemaError> {
        Ok(Arc::new(Self::Number(NumberLexeme::new(schema, integer)?)))
    }

    /// A native tool argument checked by the string predicate of `schema`,
    /// ending before `delimiter` (`JsonSchemaLexeme::RawString`).
    pub(crate) fn raw_string(schema: &Value, delimiter: &str) -> Result<Arc<Self>, SchemaError> {
        let string = StringLexeme::new(schema, None)?;
        Ok(Arc::new(Self::RawString(RawStringLexeme::new(string, delimiter))))
    }

    /// Native reasoning ending at `end`: at `close` or at a complete
    /// `tool_prefix` (`JsonSchemaLexeme::Reasoning`).
    pub(crate) fn reasoning(tool_prefix: &str, end: ReasoningEnd, close: &str) -> Arc<Self> {
        Arc::new(Self::Reasoning(ReasoningLexeme::new(tool_prefix, end, close)))
    }

    /// Whether native reasoning may take any nonempty token without '<'
    /// here (`PlainReasoning`); other lexemes opt out.
    pub(crate) fn plain_reasoning(&self, state: &LexemeState) -> bool {
        match self {
            Self::Reasoning(reasoning) => reasoning.plain(state),
            _ => false,
        }
    }

    /// Rejects impossible bytes before copying request state
    /// (`AllowsByte`): a superset of every valid transition.
    pub(crate) fn allows_byte(&self, byte: u8) -> bool {
        match self {
            Self::Whitespace => matches!(byte, b' ' | b'\t' | b'\r' | b'\n'),
            Self::Number(_) => matches!(byte, b'0'..=b'9' | b'-' | b'.'),
            Self::String(_) | Self::RawString(_) | Self::Reasoning(_) => true,
        }
    }

    pub(crate) fn check(&self, bytes: &[u8]) -> Match {
        match self {
            Self::Whitespace => {
                let mut state = LexemeState::default();
                let mut result = Match::new(true, false);
                for &byte in bytes {
                    result = whitespace_advance(&mut state, byte);
                    if !result.prefix && !result.complete {
                        return Match::REJECT;
                    }
                }
                result
            }
            Self::Number(number) => number.check(bytes),
            Self::String(string) => string.check(bytes),
            Self::RawString(raw) => raw.check(bytes),
            Self::Reasoning(reasoning) => reasoning.check(bytes),
        }
    }

    pub(crate) fn advance(&self, state: &mut LexemeState, byte: u8) -> Match {
        match self {
            Self::Whitespace => whitespace_advance(state, byte),
            Self::Number(number) => {
                state.push(byte);
                number.check(state.as_slice())
            }
            Self::String(string) => string.advance(state, byte),
            Self::RawString(raw) => raw.advance(state, byte),
            Self::Reasoning(reasoning) => reasoning.advance(state, byte),
        }
    }

    /// Whether token-trie walks may intern the states this lexeme reaches
    /// (`CacheTransitions`); numbers keep their text.
    pub(crate) fn cache_transitions(&self) -> bool {
        !matches!(self, Self::Number(_))
    }

    pub(crate) fn canonical_mask_state(&self, state: &mut LexemeState, token_bytes: usize) {
        match self {
            Self::String(string) => string.canonical_mask_state(state, token_bytes),
            Self::RawString(raw) => raw.canonical_mask_state(state, token_bytes),
            _ => {}
        }
    }

    /// Whether a finite enum/const value satisfies the predicate
    /// (`AcceptValue`).
    pub(crate) fn accept_value(&self, value: &Value) -> Result<bool, SchemaError> {
        match self {
            Self::Number(number) => number.accept_value(value),
            _ => Ok(self.check(dump(value)?.as_bytes()).complete),
        }
    }
}

/// `json::Value::dump`, whose only failure (a non-finite number) is an
/// `std::invalid_argument` in C++.
pub(crate) fn dump(value: &Value) -> Result<String, SchemaError> {
    value.dump().map_err(|error| SchemaError::Invalid(error.message().to_owned()))
}

/// The least common multiple of two `multipleOf` steps
/// (`IntersectMultipleOf`), exact in gufo-json-schema.
pub(crate) fn intersect_multiple_of(a: &Value, b: &Value) -> Result<Value, SchemaError> {
    let (a, b) = (Keyword::of(Some(a), true)?, Keyword::of(Some(b), true)?);
    let common = gufo_json_schema::intersect_multiple_of(&a.value(), &b.value())?;
    // A parse failure is a `std::runtime_error` in C++.
    let result = json::parse(&common).map_err(|error| SchemaError::runtime(error.message()))?;
    // A double must hold the exact least common multiple.
    let equal = result.is_number()
        && result.as_double(0.0).is_finite()
        && gufo_json_schema::number_equal(dump(&result)?.as_bytes(), &common)?;
    if !equal {
        return Err(invalid("combined multipleOf exceeds the exact schema-number range"));
    }
    Ok(result)
}

/// The schema a string format denotes (`JsonSchemaLexeme::Format`).
pub(crate) fn format(format: &str) -> Result<Value, SchemaError> {
    let (pattern, cap) = gufo_json_schema::format(format.as_bytes())?;
    let mut schema = Value::object();
    schema.set("pattern", pattern);
    if cap != u32::MAX {
        schema.set("maxLength", f64::from(cap));
    }
    Ok(schema)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lexeme's match as Gufo's `json_schema_test.cpp` names it.
    fn name(result: Match) -> &'static str {
        match (result.prefix, result.complete) {
            (true, true) => "PC",
            (true, false) => "P",
            (false, true) => "C",
            (false, false) => "-",
        }
    }

    fn string(schema: &str) -> Arc<JsonSchemaLexeme> {
        JsonSchemaRegexCache::default().string(&json::parse_str(schema).unwrap()).unwrap()
    }

    /// A pattern under `maxLength` is checked only where the bound can
    /// matter, and still refuses a character, spelled or escaped, that no
    /// accepted value continues (`Strings` of `json_schema_test.cpp`).
    #[test]
    fn bounded_pattern_strings() {
        let lexeme = string(r#"{"pattern":"^(?:ab)*c$","maxLength":5}"#);
        for (text, expected) in
            [(r#""ababc""#, "C"), (r#""ababa"#, "-"), (r#""ababa"#, "-"), (r#""x"#, "-")]
        {
            assert_eq!(name(lexeme.check(text.as_bytes())), expected, "{text}");
        }
    }

    /// A raw string stops at its complete delimiter also past 256 bytes,
    /// where the matched count no longer fits a byte (`json_schema_test.cpp`
    /// `main`, Gufo #1882).
    #[test]
    fn long_raw_string_delimiters() {
        for length in [255, 256, 257, 513] {
            let delimiter = "x".repeat(length);
            let lexeme =
                JsonSchemaLexeme::raw_string(&json::parse_str("{}").unwrap(), &delimiter).unwrap();
            assert!(lexeme.check(&delimiter.as_bytes()[1..]).prefix, "{length}");
            assert!(!lexeme.check(delimiter.as_bytes()).prefix, "{length}");
        }
    }
}
