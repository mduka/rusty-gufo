//! Grammar-forced bytes and their tokens (`json_constraint_forced.cpp`): the
//! literal bytes a state requires next, bridged across optional JSON
//! whitespace in the style the output has shown, and their split into
//! vocabulary tokens, for speculative drafts that verification keeps or
//! rejects like any other.

use super::lexeme::JsonSchemaLexeme;
use super::{ByteClass, ConstraintVocabulary, JsonConstraint, LEXEME, State, TERMINAL};
use crate::text::Result;

/// The JSON whitespace an output has used so far
/// (`JsonConstraint::WhitespaceStyle`): after `{` or `[`, after `:`, after
/// `,` and before `}` or `]`, each meaningful only once its `has_` flag is
/// set.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WhitespaceStyle {
    pub after_open: String,
    pub after_colon: String,
    pub after_comma: String,
    pub before_close: String,
    pub has_open: bool,
    pub has_colon: bool,
    pub has_comma: bool,
    pub has_close: bool,
}

impl WhitespaceStyle {
    /// Whether objects and arrays put their members on separate lines.
    fn pretty_indented(&self) -> bool {
        (self.has_open && self.after_open.contains('\n'))
            || (self.has_comma && self.after_comma.contains('\n'))
    }

    /// The whitespace before a single `forced` byte that follows `prev`
    /// where the grammar also admits optional whitespace; `None` stops the
    /// prefix.
    fn bridge(&self, forced: u8, prev: u8, depth_changed: bool) -> Option<&str> {
        let pretty_indented = self.pretty_indented();
        if depth_changed && pretty_indented {
            return None;
        }
        let closes = forced == b'}' || forced == b']';
        if forced == b':' || forced == b',' || prev == b' ' || prev == b'\t' {
            return Some("");
        }
        if prev == b'\n' {
            let ws = if closes {
                if !self.has_close {
                    return None;
                }
                &self.before_close
            } else if self.has_comma {
                &self.after_comma
            } else if self.has_open {
                &self.after_open
            } else {
                return None;
            };
            return Some(ws.strip_prefix('\n').unwrap_or(ws));
        }
        if closes {
            if self.has_close {
                return Some(&self.before_close);
            }
            return (self.has_open && !pretty_indented).then_some("");
        }
        match prev {
            b':' => self.has_colon.then_some(self.after_colon.as_str()),
            b',' if self.has_comma => Some(&self.after_comma),
            b',' | b'{' | b'[' => self.has_open.then_some(self.after_open.as_str()),
            0 => Some(""),
            _ => None,
        }
    }
}

impl JsonConstraint {
    /// The literal bytes `state` requires next, up to `max_bytes`, stopping
    /// before any grammar choice, completion or reasoning span
    /// (`ForcedPrefix`). With a `style`, optional JSON whitespace before a
    /// single forced byte is bridged in that style; `previous_byte` is the
    /// output's last byte, or 0.
    pub fn forced_prefix(
        &self,
        state: &State,
        max_bytes: usize,
        style: Option<&WhitespaceStyle>,
        previous_byte: u8,
    ) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        if state.is_empty() || max_bytes == 0 || self.complete(state) || self.in_reasoning(state) {
            return Ok(out);
        }
        out.reserve(max_bytes.min(64));
        let mut current = state.clone();
        let mut prev = previous_byte;
        let mut depth_changed = false;
        while out.len() < max_bytes {
            if current.is_empty() || self.complete(&current) || self.in_reasoning(&current) {
                break;
            }
            let mut bytes = ByteClass::default();
            let mut optional_ws = false;
            let mut blocked = false;
            for stack in &current {
                let Some(&symbol) = stack.symbols.last() else {
                    blocked = true;
                    break;
                };
                if symbol & LEXEME == 0 {
                    bytes.insert_all(&self.classes[(symbol & !TERMINAL) as usize]);
                } else if matches!(
                    *self.lexemes[(symbol & !LEXEME) as usize],
                    JsonSchemaLexeme::Whitespace
                ) {
                    optional_ws = true;
                } else {
                    blocked = true;
                    break;
                }
            }
            let forced = if blocked { None } else { bytes.only() };
            let Some(forced) = forced else {
                // Even where the value after ':' offers a choice (boolean,
                // number, union), the observed post-colon space (`": "`) lets
                // a pretty-printing BPE tokenizer match its merged `": "`
                // token instead of stopping at a bare `":`.
                if optional_ws
                    && let Some(style) = style
                    && !out.is_empty()
                    && prev == b':'
                    && style.has_colon
                    && !style.after_colon.is_empty()
                    && out.len() + style.after_colon.len() <= max_bytes
                    && self.advance_through(&current, style.after_colon.as_bytes())?.is_some()
                {
                    out.extend_from_slice(style.after_colon.as_bytes());
                }
                break;
            };
            let ws: &[u8] = if optional_ws {
                let Some(ws) = style.and_then(|style| style.bridge(forced, prev, depth_changed))
                else {
                    break;
                };
                ws.as_bytes()
            } else {
                &[]
            };
            if out.len() + ws.len() + 1 > max_bytes {
                break;
            }
            let Some(next) = self.advance_through(&current, ws)? else {
                break;
            };
            let next = self.advance(&next, forced)?;
            if next.is_empty() {
                break;
            }
            out.extend_from_slice(ws);
            out.push(forced);
            depth_changed |= matches!(forced, b'{' | b'[' | b'}' | b']');
            prev = forced;
            current = next;
        }
        Ok(out)
    }

    /// The state after `bytes`, or `None` once one of them leaves the
    /// grammar.
    fn advance_through(&self, state: &State, bytes: &[u8]) -> Result<Option<State>> {
        let mut next = state.clone();
        for &byte in bytes {
            next = self.advance(&next, byte)?;
            if next.is_empty() {
                return Ok(None);
            }
        }
        Ok(Some(next))
    }
}

fn json_punctuation(byte: u8) -> bool {
    matches!(byte, b'"' | b':' | b',' | b'{' | b'}' | b'[' | b']')
}

/// The cheapest split of a prefix of the forced bytes up to some position.
#[derive(Debug, Clone, Copy)]
struct Split {
    count: u32,
    id_sum: u64,
    prev: usize,
    token: u32,
}

const UNREACHED: Split = Split { count: u32::MAX, id_sum: u64::MAX, prev: 0, token: u32::MAX };

impl ConstraintVocabulary {
    /// `bytes` split into at most `max_tokens` tokens the grammar admits
    /// from `state` (`TokenizeForcedPrefix`). A Viterbi pass over the trie
    /// takes the fewest tokens, then the lowest sum of token IDs: in BPE
    /// vocabularies lower IDs are earlier merges, so among equally long
    /// splits this picks the canonical one (`customer` + `_record` over
    /// `customer_r` + `ecord`). No token may mix ASCII letters with JSON
    /// punctuation. The split covers the longest reachable prefix and ends
    /// before the first token the grammar refuses.
    pub fn tokenize_forced_prefix(
        &self,
        grammar: &JsonConstraint,
        state: &State,
        bytes: &[u8],
        max_tokens: usize,
    ) -> Result<Vec<u32>> {
        if bytes.is_empty() || max_tokens == 0 {
            return Ok(Vec::new());
        }
        let mut splits = vec![UNREACHED; bytes.len() + 1];
        splits[0] = Split { count: 0, id_sum: 0, prev: 0, token: u32::MAX };
        let mut farthest = 0;
        for start in 0..bytes.len() {
            let from = splits[start];
            if from.count == u32::MAX {
                continue;
            }
            let mut node = 0usize;
            let mut letter = false;
            let mut punctuation = false;
            for (step, &want) in bytes[start..].iter().enumerate() {
                if want.is_ascii_alphabetic() {
                    letter = true;
                } else if json_punctuation(want) {
                    punctuation = true;
                }
                if step > 0 && letter && punctuation {
                    break;
                }
                let Some(&(child, _)) = self.trie.edges(node).iter().find(|&&(_, b)| b == want)
                else {
                    break;
                };
                node = child as usize;
                let Some(token) = self
                    .trie
                    .tokens(node)
                    .iter()
                    .copied()
                    .filter(|&token| !self.pieces[token as usize].stop)
                    .min()
                else {
                    continue;
                };
                let end = start + step + 1;
                let count = from.count + 1;
                let id_sum = from.id_sum + u64::from(token);
                if (count, id_sum) < (splits[end].count, splits[end].id_sum) {
                    splits[end] = Split { count, id_sum, prev: start, token };
                    farthest = farthest.max(end);
                }
            }
        }
        let mut path = Vec::new();
        let mut position = farthest;
        while position > 0 {
            path.push(splits[position].token);
            position = splits[position].prev;
        }
        path.reverse();
        let mut tokens = Vec::with_capacity(max_tokens.min(path.len()));
        let mut current = state.clone();
        for token in path {
            if tokens.len() >= max_tokens || !self.allows(grammar, &current, token)? {
                break;
            }
            current = self.accept(grammar, &current, token)?;
            tokens.push(token);
        }
        Ok(tokens)
    }
}
