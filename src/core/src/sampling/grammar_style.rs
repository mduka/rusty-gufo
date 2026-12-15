//! The JSON formatting a constrained output has shown
//! (`SamplerState::GrammarStyle` of `sampling.cpp`), learned from the bytes
//! of its accepted tokens outside strings and reasoning. Grammar drafts
//! bridge optional whitespace in this style; it never changes which token
//! is sampled.

use crate::json_constraint::WhitespaceStyle;

const IN_STRING: u16 = 1 << 0;
const ESCAPED: u16 = 1 << 1;
const WS_NEWLINE: u16 = 1 << 2;
const OPEN_SEEN: u16 = 1 << 3;
const OPEN_NEWLINE: u16 = 1 << 4;
const COLON_SEEN: u16 = 1 << 5;
const COLON_SPACE: u16 = 1 << 6;
const COMMA_SEEN: u16 = 1 << 7;
const COMMA_NEWLINE: u16 = 1 << 8;

/// The whitespace after the last `{`, `[`, `:` or `,` (`ws_anchor`) and
/// what each separator was last followed by. Bytes are 0 before any.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct GrammarStyle {
    pub(super) last_byte: u8,
    ws_anchor: u8,
    ws_indent: u8,
    brace_depth: u8,
    open_indent: u8,
    indent_step: u8,
    comma_indent: u8,
    flags: u16,
}

impl GrammarStyle {
    /// Learns from the output's next `bytes` (`ObserveGrammarBytes`).
    pub(super) fn observe(&mut self, bytes: &[u8]) {
        for &c in bytes {
            if self.flags & IN_STRING != 0 {
                if self.flags & ESCAPED != 0 {
                    self.flags &= !ESCAPED;
                } else if c == b'\\' {
                    self.flags |= ESCAPED;
                } else if c == b'"' {
                    self.flags &= !IN_STRING;
                    self.last_byte = b'"';
                }
                continue;
            }
            if matches!(c, b' ' | b'\t' | b'\n' | b'\r') {
                self.last_byte = c;
                if self.ws_anchor != 0 {
                    if c == b'\n' {
                        self.flags |= WS_NEWLINE;
                        self.ws_indent = 0;
                    } else if (c == b' ' || c == b'\t') && self.ws_indent < 32 {
                        self.ws_indent += 1;
                    }
                }
                continue;
            }
            if self.ws_anchor != 0 {
                self.close_whitespace(c);
            }
            match c {
                b'"' => {
                    self.flags |= IN_STRING;
                    self.flags &= !ESCAPED;
                }
                b'{' | b'[' => {
                    if self.brace_depth < 64 {
                        self.brace_depth += 1;
                    }
                    self.open_whitespace(c);
                }
                b'}' | b']' => self.brace_depth = self.brace_depth.saturating_sub(1),
                b':' | b',' => self.open_whitespace(c),
                _ => {}
            }
            self.last_byte = c;
        }
    }

    fn open_whitespace(&mut self, anchor: u8) {
        self.ws_anchor = anchor;
        self.ws_indent = 0;
        self.flags &= !WS_NEWLINE;
    }

    /// Records the whitespace that followed the anchor, ended by `c`.
    fn close_whitespace(&mut self, c: u8) {
        let newline = self.flags & WS_NEWLINE != 0;
        match self.ws_anchor {
            b'{' | b'[' if c != b'}' && c != b']' => {
                self.flags |= OPEN_SEEN;
                if newline {
                    self.flags |= OPEN_NEWLINE;
                    if let Some(step) = self.ws_indent.checked_div(self.brace_depth)
                        && step > 0
                    {
                        self.indent_step = step;
                    }
                } else {
                    self.flags &= !OPEN_NEWLINE;
                    self.open_indent = self.ws_indent;
                }
            }
            b':' => {
                self.flags |= COLON_SEEN;
                if !newline && self.ws_indent > 0 {
                    self.flags |= COLON_SPACE;
                } else {
                    self.flags &= !COLON_SPACE;
                }
            }
            b',' => {
                self.flags |= COMMA_SEEN;
                if newline {
                    self.flags |= COMMA_NEWLINE;
                } else {
                    self.flags &= !COMMA_NEWLINE;
                }
                self.comma_indent = self.ws_indent;
            }
            _ => {}
        }
        self.ws_anchor = 0;
        self.ws_indent = 0;
        self.flags &= !WS_NEWLINE;
    }

    /// The style drafts follow (`CurrentWhitespaceStyle`). With
    /// `match_separators`, one-line output spaces both separators alike
    /// (`", "` with `": "`, or neither): before the first of a kind, it
    /// takes the other's spacing.
    pub(super) fn whitespace(&self, match_separators: bool) -> WhitespaceStyle {
        let mut style = WhitespaceStyle::default();
        if self.flags & OPEN_SEEN != 0 {
            style.has_open = true;
            style.has_close = true;
            if self.flags & OPEN_NEWLINE != 0 {
                let step = usize::from(self.indent_step);
                let depth = usize::from(self.brace_depth);
                style.after_open = format!("\n{}", " ".repeat((step * depth).min(32)));
                style.before_close =
                    format!("\n{}", " ".repeat((step * depth.saturating_sub(1)).min(32)));
            } else if self.open_indent > 0 {
                let spaces = " ".repeat(usize::from(self.open_indent).min(4));
                style.after_open.clone_from(&spaces);
                style.before_close = spaces;
            }
        }
        if self.flags & COLON_SEEN != 0 {
            style.has_colon = true;
            if self.flags & COLON_SPACE != 0 {
                style.after_colon = " ".into();
            }
        }
        if self.flags & COMMA_SEEN != 0 {
            style.has_comma = true;
            if self.flags & COMMA_NEWLINE != 0 {
                style.after_comma =
                    format!("\n{}", " ".repeat(usize::from(self.comma_indent).min(32)));
            } else if self.comma_indent > 0 {
                style.after_comma = " ".repeat(usize::from(self.comma_indent).min(4));
            }
        }
        // Only drafts follow this guess; verification keeps the model's own
        // choice.
        if match_separators && self.flags & OPEN_NEWLINE == 0 {
            if !style.has_comma && style.has_colon {
                style.has_comma = true;
                style.after_comma.clone_from(&style.after_colon);
            } else if !style.has_colon && style.has_comma && self.flags & COMMA_NEWLINE == 0 {
                style.has_colon = true;
                if !style.after_comma.is_empty() {
                    style.after_colon = " ".into();
                }
            }
        }
        style
    }
}
