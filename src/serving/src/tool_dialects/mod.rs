//! The tool-call dialects whose calls the server reads back from generated
//! text: the built-in Qwen scanner and the scanners of the registered
//! dialects (Gufo 0.39.0's `ext::ToolDialect`), DeepSeek's DSML, Gemma 4
//! and Inkling 2, and a runner's own dialect
//! ([`TextModelRunner::tool_dialect`](gufo_core::text::TextModelRunner::tool_dialect)).
//! Each scanner reports calls exactly as written; the generation parser
//! (gufo-generation-parse) applies the declared schemas.

use gufo_core::json_constraint::{ToolFormat, ToolSyntax};
use gufo_core::text::ToolDialect;
use gufo_generation_parse::config::DialectScan;

pub mod deepseek;
pub mod gemma4;
pub mod inkling2;
pub mod qwen;

/// A registered dialect with its own call scanner.
#[derive(Debug, Clone, Copy)]
pub enum Dialect {
    DeepSeek,
    Gemma4,
    Inkling2,
    /// The runner's own.
    Runner(&'static dyn ToolDialect),
}

impl Dialect {
    /// The dialect's openers (`ToolDialect::markers`).
    pub fn markers(self) -> &'static [&'static str] {
        match self {
            Self::DeepSeek => &deepseek::MARKERS,
            Self::Gemma4 => &gemma4::MARKERS,
            Self::Inkling2 => &inkling2::MARKERS,
            Self::Runner(dialect) => dialect.markers(),
        }
    }

    /// Complete native call headers which end a constrained reasoning phase
    /// (`ToolDialect::reasoning_markers`).
    pub fn reasoning_markers(self) -> &'static [&'static str] {
        match self {
            Self::DeepSeek => &deepseek::REASONING_MARKERS,
            Self::Gemma4 => &[],
            Self::Inkling2 => &inkling2::REASONING_MARKERS,
            Self::Runner(dialect) => dialect.reasoning_markers(),
        }
    }

    /// The native call syntax the dialect registers (`ToolDialect::syntax`).
    pub fn syntax(self) -> Option<&'static ToolSyntax> {
        match self {
            Self::DeepSeek => ToolFormat::DeepSeek.syntax(),
            Self::Gemma4 => ToolFormat::Gemma4.syntax(),
            Self::Inkling2 => ToolFormat::Inkling2.syntax(),
            Self::Runner(dialect) => Some(dialect.syntax()),
        }
    }

    /// Framing removed after an accepted call (`ToolDialect::closers`).
    pub fn closers(self) -> &'static [&'static str] {
        match self {
            Self::DeepSeek => &[],
            Self::Gemma4 => &gemma4::CLOSERS,
            Self::Inkling2 => &inkling2::CLOSERS,
            Self::Runner(dialect) => dialect.closers(),
        }
    }

    /// `ToolDialect::scan_tool_calls`: the calls of `text` opened by one of
    /// `markers`, with the byte ranges of their closed blocks; `partial` also
    /// reports the one unfinished call later text could complete.
    pub fn scan(self, text: &[u8], markers: &[&[u8]], partial: bool) -> DialectScan {
        match self {
            Self::DeepSeek => deepseek::scan_tool_calls(text, markers, partial),
            Self::Gemma4 => gemma4::scan_tool_calls(text, markers, partial),
            Self::Inkling2 => inkling2::scan_tool_calls(text, markers, partial),
            Self::Runner(dialect) => dialect.scan(text, markers, partial),
        }
    }
}

/// `std::isspace` in the C locale: the scanners trim with ASCII whitespace,
/// so parser decisions do not depend on Unicode table updates.
pub(crate) fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\x0b' | b'\x0c' | b'\r')
}

/// `value` without leading and trailing ASCII whitespace (`TrimAscii`); a
/// subslice of `value`, so [`offset`] still locates it.
pub(crate) fn trim_ascii(value: &[u8]) -> &[u8] {
    let mut begin = 0;
    let mut end = value.len();
    while begin < end && is_space(value[begin]) {
        begin += 1;
    }
    while end > begin && is_space(value[end - 1]) {
        end -= 1;
    }
    &value[begin..end]
}

/// The first `needle` in `haystack` at or after `from`.
pub(crate) fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    let tail = haystack.get(from..)?;
    memchr::memmem::find(tail, needle).map(|at| at + from)
}

/// Where `inner`, a subslice of `outer`, begins in it.
pub(crate) fn offset(outer: &[u8], inner: &[u8]) -> usize {
    inner.as_ptr() as usize - outer.as_ptr() as usize
}

/// Holds back a possible closing delimiter until its next byte
/// disambiguates it (`BeforePartialDelimiter`).
pub(crate) fn before_partial_delimiter<'v>(value: &'v [u8], delimiter: &[u8]) -> &'v [u8] {
    for size in (1..=value.len().min(delimiter.len())).rev() {
        if delimiter.starts_with(&value[value.len() - size..]) {
            return &value[..value.len() - size];
        }
    }
    value
}
