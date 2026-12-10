//! The prompt tokenizer: h3.c's byte-level BPE over the checkpoint's
//! `tokenizer.json` (read by `gufo-tokenizer-json`), NFC normalization and
//! its own pretokenizer over Unicode general categories (ICU `u_charType` in
//! C++).
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/tokenizer.cpp` and
//! `tokenizer.hpp` (from antirez/h3.c `h3_tokenizer.m` at `8974cc05`, MIT).
//!
//! Owner: WP1 (host foundation); S1 adds the shared types and signatures.
//!
//! The algorithm is Gufo's as written, not gufo-core's [`BpeTokenizer`]:
//! the pretokenizer is h3.c's hand-written loop rather than the Qwen split
//! regex, merges apply to every occurrence of the best pair at once and a
//! repeated merge is an error. The Unicode answers come from the tables
//! gufo-core checks against ICU 78 ([`gufo_core::unicode`]: letters, numbers
//! and `White_Space` as `u_charType` and `u_isUWhiteSpace` give them) and
//! `unicode-normalization`'s NFC, which the same check covers.
//!
//! [`BpeTokenizer`]: gufo_core::bpe::BpeTokenizer

use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use gufo_core::qwen_tokenizer::control_tokens as ct;
use gufo_core::unicode;
use gufo_tokenizer_json::ParseError;
use unicode_normalization::UnicodeNormalization;

use crate::runtime::{Error, Result};

/// The largest `tokenizer.json` read (`kMaximumTokenizerBytes`).
const MAXIMUM_TOKENIZER_BYTES: u64 = 32 << 20;
/// The largest token ID the parser accepts.
const MAXIMUM_TOKEN_ID: u32 = 1 << 24;
/// Between the two symbols of a merge key (`kPairSeparator`).
const PAIR_SEPARATOR: char = '\0';
/// Code points of the byte-level alphabet: 256 bytes, 68 of them moved past
/// 255.
const BYTE_DECODER_SIZE: usize = 324;

/// The added tokens of the pinned H3 tokenizer and their IDs
/// (`ValidatePinnedContract`, with the Qwen family's `tokenization::k*`).
const PINNED_SPECIALS: [(&str, u32); 14] = [
    (ct::END_OF_TEXT, 151_643),
    (ct::IM_START, 151_644),
    (ct::IM_END, 151_645),
    (ct::OBJECT_REF_START, 151_646),
    (ct::OBJECT_REF_END, 151_647),
    (ct::BOX_START, 151_648),
    (ct::BOX_END, 151_649),
    (ct::QUAD_START, 151_650),
    (ct::QUAD_END, 151_651),
    (ct::VISION_START, 151_652),
    (ct::VISION_END, 151_653),
    (ct::VISION_PAD, 151_654),
    (ct::IMAGE_PAD, 151_655),
    (ct::VIDEO_PAD, 151_656),
];

/// `Tokenizer::LoadOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenizerOptions {
    /// The file must be the pinned H3 tokenizer (vocabulary sizes, pad and
    /// added tokens).
    pub require_pinned_h3_contract: bool,
}

impl Default for TokenizerOptions {
    fn default() -> Self {
        Self { require_pinned_h3_contract: true }
    }
}

/// An added token (`AddedToken`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct AddedToken {
    content: String,
    id: u32,
}

/// The prompt tokenizer (`Tokenizer`).
#[derive(Clone, Default)]
pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    /// By ID, up to the largest vocabulary or added-token ID.
    inverse_vocab: Vec<Option<String>>,
    merge_ranks: HashMap<String, u32>,
    added_tokens: HashMap<String, u32>,
    inverse_added: Vec<Option<String>>,
    /// Longest first, then by bytes: the order the encoder tries them in.
    added_alternatives: Vec<AddedToken>,
    byte_encoder: Vec<String>,
    byte_decoder: Vec<i16>,
}

impl fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocabulary", &self.vocab.len())
            .field("merges", &self.merge_ranks.len())
            .field("added_tokens", &self.added_tokens.len())
            .finish()
    }
}

/// A code point of a UTF-8 text with its byte range (`Codepoint`).
#[derive(Debug, Clone, Copy)]
struct Codepoint {
    value: char,
    begin: usize,
    end: usize,
}

fn codepoints(text: &str) -> Vec<Codepoint> {
    text.char_indices()
        .map(|(begin, value)| Codepoint { value, begin, end: begin + value.len_utf8() })
        .collect()
}

fn is_letter(value: char) -> bool {
    unicode::is_letter(value)
}

fn is_number(value: char) -> bool {
    unicode::is_number(value)
}

/// `IsSpace`: `White_Space` and the four ASCII separators U+001C..U+001F.
fn is_space(value: char) -> bool {
    unicode::is_space(value) || ('\u{1c}'..='\u{1f}').contains(&value)
}

fn is_newline(value: char) -> bool {
    value == '\r' || value == '\n'
}

/// `ContractionLength`: `'s`, `'t`, `'re`, `'ve`, `'m`, `'ll` or `'d` at
/// `index`, ASCII case-insensitive.
fn contraction_length(points: &[Codepoint], index: usize) -> usize {
    const VALUES: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];
    if points[index].value != '\'' {
        return 0;
    }
    for candidate in VALUES {
        if candidate.len() > points.len() - index {
            continue;
        }
        let matches = candidate.bytes().enumerate().skip(1).all(|(offset, byte)| {
            points[index + offset].value.to_ascii_lowercase() == byte as char
        });
        if matches {
            return candidate.len();
        }
    }
    0
}

/// `Slice`: the text of code points `begin..end`.
fn slice<'t>(text: &'t str, points: &[Codepoint], begin: usize, end: usize) -> &'t str {
    &text[points[begin].begin..points[end - 1].end]
}

/// `Pretokenize`: NFC, then h3.c's split into contractions, letter runs
/// with one leading non-letter, single digits, punctuation runs and
/// whitespace.
fn pretokenize(input: &str) -> Result<Vec<String>> {
    let text: String = input.nfc().collect();
    let points = codepoints(&text);
    let mut pieces = Vec::new();
    let mut index = 0;
    while index < points.len() {
        let contraction = contraction_length(&points, index);
        if contraction != 0 {
            pieces.push(slice(&text, &points, index, index + contraction).to_owned());
            index += contraction;
            continue;
        }
        let value = points[index].value;
        let letter_start = if is_letter(value) {
            Some(index)
        } else if !is_newline(value)
            && !is_number(value)
            && index + 1 < points.len()
            && is_letter(points[index + 1].value)
        {
            Some(index + 1)
        } else {
            None
        };
        if let Some(start) = letter_start {
            let mut stop = start;
            while stop < points.len() && is_letter(points[stop].value) {
                stop += 1;
            }
            pieces.push(slice(&text, &points, index, stop).to_owned());
            index = stop;
            continue;
        }
        if is_number(value) {
            pieces.push(slice(&text, &points, index, index + 1).to_owned());
            index += 1;
            continue;
        }
        let other = |point: &Codepoint| {
            !is_space(point.value) && !is_letter(point.value) && !is_number(point.value)
        };
        let punctuation_start = index
            + usize::from(value == ' ' && index + 1 < points.len() && other(&points[index + 1]));
        let mut stop = punctuation_start;
        while stop < points.len() && other(&points[stop]) {
            stop += 1;
        }
        if stop > punctuation_start {
            while stop < points.len() && is_newline(points[stop].value) {
                stop += 1;
            }
            pieces.push(slice(&text, &points, index, stop).to_owned());
            index = stop;
            continue;
        }
        if is_space(value) {
            let mut whitespace_end = index + 1;
            while whitespace_end < points.len() && is_space(points[whitespace_end].value) {
                whitespace_end += 1;
            }
            let newline_end =
                (index..whitespace_end).rev().find(|&cursor| is_newline(points[cursor].value));
            let piece_end = if let Some(newline) = newline_end {
                newline + 1
            } else if whitespace_end == points.len() {
                whitespace_end
            } else if whitespace_end - index > 1 {
                whitespace_end - 1
            } else {
                index + 1
            };
            pieces.push(slice(&text, &points, index, piece_end).to_owned());
            index = piece_end;
            continue;
        }
        return Err(Error::runtime("unable to pre-tokenize input"));
    }
    Ok(pieces)
}

/// `PairKey`: the merge table's key of two symbols.
fn pair_key(left: &str, right: &str) -> String {
    let mut key = String::with_capacity(left.len() + right.len() + 1);
    key.push_str(left);
    key.push(PAIR_SEPARATOR);
    key.push_str(right);
    key
}

/// A load failure (`json::Error` in Gufo).
fn load_error(message: impl fmt::Display) -> Error {
    Error::runtime(format!("MiniMax H3 tokenizer load failed: {message}"))
}

impl Tokenizer {
    pub const PAD_TOKEN_ID: u32 = 151_643;
    pub const EMBEDDING_VOCAB_SIZE: u32 = 151_936;
    pub const BASE_VOCABULARY_SIZE: u32 = 151_643;
    pub const TOKENIZER_VOCABULARY_SIZE: u32 = 151_669;

    /// Reads a `tokenizer.json` (`Load`).
    pub fn load(path: &Path, options: &TokenizerOptions) -> Result<Self> {
        let size = std::fs::metadata(path)
            .ok()
            .map(|metadata| metadata.len())
            .filter(|&size| size <= MAXIMUM_TOKENIZER_BYTES)
            .ok_or_else(|| load_error("cannot read tokenizer file"))?;
        let contents = std::fs::read(path).map_err(|_| load_error("cannot open tokenizer file"))?;
        if contents.len() as u64 != size {
            return Err(load_error("cannot read tokenizer file"));
        }
        let parsed = gufo_tokenizer_json::parse(&contents, MAXIMUM_TOKEN_ID).map_err(|error| {
            let (ParseError::Invalid(message) | ParseError::Internal(message)) = error;
            load_error(if message.is_empty() {
                "invalid tokenizer.json".to_owned()
            } else {
                message
            })
        })?;
        let meta = &parsed.meta;
        if !meta.has_model
            || !meta.has_normalizer
            || !meta.has_vocab
            || !meta.has_merges
            || meta.model_type != "BPE"
            || !meta.has_unk_token
            || !meta.unk_token_is_null
            || meta.normalizer_type != "NFC"
        {
            return Err(load_error("unexpected tokenizer specification"));
        }

        let mut tokenizer = Self::default();
        let mut maximum_id = 0u32;
        tokenizer.vocab.reserve(parsed.vocab.len());
        for entry in &parsed.vocab {
            if tokenizer.vocab.insert(entry.token.clone(), entry.id).is_some() {
                return Err(load_error("duplicate tokenizer vocabulary symbol"));
            }
            maximum_id = maximum_id.max(entry.id);
        }
        tokenizer.merge_ranks.reserve(parsed.merges.len());
        for (rank, entry) in parsed.merges.iter().enumerate() {
            if entry.left.is_empty()
                || entry.right.is_empty()
                || tokenizer
                    .merge_ranks
                    .insert(pair_key(&entry.left, &entry.right), rank as u32)
                    .is_some()
            {
                return Err(load_error("invalid or duplicate tokenizer merge"));
            }
        }
        for entry in &parsed.added_tokens {
            if !entry.flags_valid
                || entry.single_word
                || entry.lstrip
                || entry.rstrip
                || entry.normalized
            {
                return Err(load_error("unsupported added-token policy"));
            }
            if entry.content.is_empty() {
                return Err(load_error("invalid added token"));
            }
            if tokenizer.added_tokens.insert(entry.content.clone(), entry.id).is_some() {
                return Err(load_error("duplicate added-token content"));
            }
            tokenizer
                .added_alternatives
                .push(AddedToken { content: entry.content.clone(), id: entry.id });
            maximum_id = maximum_id.max(entry.id);
        }

        let ids = maximum_id as usize + 1;
        tokenizer.inverse_vocab = vec![None; ids];
        tokenizer.inverse_added = vec![None; ids];
        for (symbol, &id) in &tokenizer.vocab {
            let slot = &mut tokenizer.inverse_vocab[id as usize];
            if slot.is_some() {
                return Err(load_error("duplicate tokenizer vocabulary ID"));
            }
            *slot = Some(symbol.clone());
        }
        for token in &tokenizer.added_alternatives {
            let slot = &mut tokenizer.inverse_added[token.id as usize];
            if slot.is_some() {
                return Err(load_error("duplicate added-token ID"));
            }
            *slot = Some(token.content.clone());
        }
        tokenizer.added_alternatives.sort_by(|left, right| {
            right
                .content
                .len()
                .cmp(&left.content.len())
                .then_with(|| left.content.cmp(&right.content))
        });

        tokenizer.byte_decoder = vec![-1; BYTE_DECODER_SIZE];
        tokenizer.byte_encoder = Vec::with_capacity(256);
        let mut extra = 0u32;
        for byte in 0..=255u8 {
            let visible = (b'!'..=b'~').contains(&byte)
                || (0xA1..=0xAC).contains(&byte)
                || (0xAE..=0xFF).contains(&byte);
            let codepoint = if visible {
                u32::from(byte)
            } else {
                extra += 1;
                256 + extra - 1
            };
            let character = char::from_u32(codepoint).expect("the byte alphabet is below U+0144");
            tokenizer.byte_encoder.push(character.to_string());
            tokenizer.byte_decoder[codepoint as usize] = i16::from(byte);
        }
        if options.require_pinned_h3_contract {
            tokenizer.validate_pinned_contract()?;
        }
        Ok(tokenizer)
    }

    /// `ValidatePinnedContract`.
    fn validate_pinned_contract(&self) -> Result<()> {
        if self.vocab.len() != Self::BASE_VOCABULARY_SIZE as usize
            || self.vocabulary_size() != Self::TOKENIZER_VOCABULARY_SIZE as usize
        {
            return Err(load_error("pinned H3 tokenizer vocabulary size mismatch"));
        }
        for (content, expected) in PINNED_SPECIALS {
            if self.added_tokens.get(content) != Some(&expected) {
                return Err(load_error(format!("pinned H3 special token mismatch: {content}")));
            }
        }
        Ok(())
    }

    /// `ApplyBpe`: the byte-level symbols of `piece`, merged by rank.
    fn apply_bpe(&self, piece: &str, ids: &mut Vec<u32>) -> Result<()> {
        let mut symbols: Vec<String> =
            piece.bytes().map(|byte| self.byte_encoder[usize::from(byte)].clone()).collect();
        while symbols.len() > 1 {
            let mut best: Option<(u32, usize)> = None;
            for index in 0..symbols.len() - 1 {
                if let Some(&rank) =
                    self.merge_ranks.get(&pair_key(&symbols[index], &symbols[index + 1]))
                    && best.is_none_or(|(best_rank, _)| rank < best_rank)
                {
                    best = Some((rank, index));
                }
            }
            let Some((_, best)) = best else {
                break;
            };
            let left = symbols[best].clone();
            let right = symbols[best + 1].clone();
            let mut merged = Vec::with_capacity(symbols.len() - 1);
            let mut index = 0;
            while index < symbols.len() {
                if index + 1 < symbols.len()
                    && symbols[index] == left
                    && symbols[index + 1] == right
                {
                    merged.push(format!("{left}{right}"));
                    index += 2;
                } else {
                    merged.push(std::mem::take(&mut symbols[index]));
                    index += 1;
                }
            }
            symbols = merged;
        }
        for symbol in &symbols {
            let Some(&id) = self.vocab.get(symbol) else {
                return Err(Error::runtime("BPE symbol is absent from vocabulary"));
            };
            ids.push(id);
        }
        Ok(())
    }

    /// `EncodePlain`: text without added tokens.
    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        for piece in pretokenize(text)? {
            self.apply_bpe(&piece, ids)?;
        }
        Ok(())
    }

    /// `Encode`: `pad_empty` turns an empty text into the pad token. Added
    /// tokens match by exact spelling, the earliest first and the longest at
    /// one position.
    pub fn encode(&self, text: &str, pad_empty: bool) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut start = 0;
        while start < text.len() {
            let mut selected: Option<(&AddedToken, usize)> = None;
            for candidate in &self.added_alternatives {
                let Some(found) = text[start..].find(candidate.content.as_str()) else {
                    continue;
                };
                let offset = start + found;
                let better = match selected {
                    None => true,
                    Some((token, selected_offset)) => {
                        offset < selected_offset
                            || (offset == selected_offset
                                && candidate.content.len() > token.content.len())
                    }
                };
                if better {
                    selected = Some((candidate, offset));
                }
            }
            let Some((token, offset)) = selected else {
                break;
            };
            if offset > start {
                self.encode_plain(&text[start..offset], &mut ids)?;
            }
            ids.push(token.id);
            start = offset + token.content.len();
        }
        if start < text.len() {
            self.encode_plain(&text[start..], &mut ids)?;
        }
        if ids.is_empty() && pad_empty {
            ids.push(Self::PAD_TOKEN_ID);
        }
        Ok(ids)
    }

    /// `EncodePrompt`: [`Tokenizer::encode`] with `pad_empty`.
    pub fn encode_prompt(&self, prompt: &str) -> Result<Vec<u32>> {
        self.encode(prompt, true)
    }

    /// `Decode`: added tokens by their spelling, every other run of tokens
    /// by its bytes, or one U+FFFD when the run is not UTF-8.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut text = String::new();
        let mut bytes = Vec::new();
        let flush = |text: &mut String, bytes: &mut Vec<u8>| {
            if bytes.is_empty() {
                return;
            }
            match std::str::from_utf8(bytes) {
                Ok(valid) => text.push_str(valid),
                Err(_) => text.push('\u{FFFD}'),
            }
            bytes.clear();
        };
        for &id in ids {
            let id = id as usize;
            if id >= self.inverse_vocab.len() {
                return Err(Error::invalid("token ID is out of range"));
            }
            if let Some(added) = &self.inverse_added[id] {
                flush(&mut text, &mut bytes);
                text.push_str(added);
                continue;
            }
            let Some(symbol) = &self.inverse_vocab[id] else {
                return Err(Error::invalid("unknown token ID"));
            };
            for value in symbol.chars() {
                match self.byte_decoder.get(value as usize) {
                    Some(&byte) if byte >= 0 => bytes.push(byte as u8),
                    _ => return Err(Error::runtime("invalid byte-level token")),
                }
            }
        }
        flush(&mut text, &mut bytes);
        Ok(text)
    }

    /// The ID of an added (special) token by its exact spelling, such as
    /// one of `gufo_core`'s Qwen control tokens (`AddedTokenId`).
    pub fn added_token_id(&self, content: &str) -> Option<u32> {
        self.added_tokens.get(content).copied()
    }

    /// `vocabulary_size`: one past the largest ID.
    pub fn vocabulary_size(&self) -> usize {
        self.inverse_vocab.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(text: &str) -> Vec<String> {
        pretokenize(text).unwrap()
    }

    #[test]
    fn pretokenizer_splits_like_h3c() {
        assert_eq!(pieces("Hello world"), ["Hello", " world"]);
        assert_eq!(pieces("don't I'M"), ["don", "'t", " I", "'M"]);
        assert_eq!(pieces("a  b"), ["a", " ", " b"]);
        assert_eq!(pieces("x \n\n  y"), ["x", " \n\n", " ", " y"]);
        assert_eq!(pieces("12 ab"), ["1", "2", " ab"]);
        assert_eq!(pieces("hi!!\n\nthere"), ["hi", "!!\n\n", "there"]);
        assert_eq!(pieces("a ... b  "), ["a", " ...", " b", "  "]);
        // U+001C..U+001F count as space, as in Gufo.
        assert_eq!(pieces("a\u{1f}\u{1f}b"), ["a", "\u{1f}", "\u{1f}b"]);
        // NFC first: e + combining acute becomes one letter.
        assert_eq!(pieces("cafe\u{301}"), ["caf\u{e9}"]);
    }

    #[test]
    fn contractions_fold_ascii_case_only() {
        let points = codepoints("'LL'Ve's");
        assert_eq!(contraction_length(&points, 0), 3);
        assert_eq!(contraction_length(&points, 3), 3);
        assert_eq!(contraction_length(&points, 6), 2);
        assert_eq!(contraction_length(&codepoints("'\u{17f}"), 0), 0);
    }
}
