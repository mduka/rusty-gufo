//! A runner's own tool-call dialect (`ext::ToolDialect`).
//!
//! The server parses calls in the built-in dialects of [`ToolFormat`]
//! (`TextModelRunner::tool_format`). A runner whose model writes another
//! call syntax hands the server its own dialect
//! ([`TextModelRunner::tool_dialect`]): Gufo registers such dialects by
//! identity and a runner names one (`ToolDialectId`); here the runner gives
//! it directly, with no registry. That one dialect then drives constrained
//! generation and the buffered and streamed parsers of every endpoint.
//!
//! [`ToolFormat`]: crate::json_constraint::ToolFormat
//! [`TextModelRunner::tool_dialect`]: super::TextModelRunner::tool_dialect

use std::fmt;

use crate::json_constraint::ToolSyntax;

pub use gufo_generation_parse::config::{DialectScan, ScannedArgument, ScannedCall};

/// A native tool-call dialect: the call syntax grammars constrain and the
/// scanner that reads calls back (`ToolDialect`). It lives for the process,
/// as Gufo's registered dialects do.
///
/// Parsing: [`Self::markers`] open a call (each holds `<`, and
/// [`Self::syntax`]'s `open` is one of them); [`Self::reasoning_markers`]
/// are complete native call headers which end a constrained reasoning
/// phase; [`Self::closers`] are closing tags the server removes when the
/// model echoes them directly after an accepted call. [`Self::scan`]
/// receives the text from the first marker to the end and the markers, and
/// returns each call it finds in order with, in `spans`, the `[begin, end)`
/// byte range of each complete call relative to `text`; text outside spans
/// is content. The server accepts a call that is `complete` and `valid`
/// and names a declared tool. Argument values are strings (`is_string`) or
/// JSON text, which the server checks against the declared schema. With
/// `partial`, the text may end inside a call: the scanner then also returns
/// the one unfinished call that later text could still complete, with
/// `complete` false, only the arguments already closed and, in
/// `unfinished`, a string argument still open, and stops. The server streams
/// these as argument deltas, so they must only grow; a call that is already
/// malformed is not returned. The final, non-partial scan is
/// authoritative.
pub trait ToolDialect: Send + Sync {
    /// The dialect's identity (`ToolDialect::id`).
    fn id(&self) -> &str;

    fn markers(&self) -> &'static [&'static str];

    fn reasoning_markers(&self) -> &'static [&'static str] {
        &[]
    }

    fn closers(&self) -> &'static [&'static str] {
        &[]
    }

    /// The native call syntax tool grammars are compiled from, unless the
    /// runner names another
    /// ([`TextModelRunner::tool_grammar_syntax`](super::TextModelRunner::tool_grammar_syntax)).
    fn syntax(&self) -> &ToolSyntax;

    /// `scan_tool_calls`.
    fn scan(&self, text: &[u8], markers: &[&[u8]], partial: bool) -> DialectScan;
}

impl fmt::Debug for dyn ToolDialect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ToolDialect").field(&self.id()).finish()
    }
}
