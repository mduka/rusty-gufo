//! Byte-level BPE over Qwen vocabularies, a port of the C++ `BpeTokenizer`
//! (Qwen3-ASR) and `QwenTokenizer` (Qwen3.8 text models). The generated token
//! IDs are part of each model's numerical contract, so the algorithm is
//! reproduced as is, including its quirks: later merge lines overriding
//! earlier ranks of the same pair, and the lenient code point decoding of
//! byte-escaped tokens. Without a pre-tokenizer (Qwen3-ASR) the text between
//! added tokens is merged as one chunk; the `qwen35` pre-tokenizer normalises
//! it to NFC and splits it like the tokenizer's Unicode regex first (`qwen2`
//! likewise, with the older regex).

use memchr::memmem::Finder;
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick};

use crate::unicode::{folds_to, is_letter, is_letter_or_mark, is_newline, is_number, is_space};

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::{Range, RangeInclusive};

pub type TokenId = u32;

/// rustc's FxHash. The vocabulary maps hash short byte strings and token
/// pairs from trusted model files; SipHash dominated building them.
#[derive(Default, Clone, Copy)]
struct FxHasher(u64);

impl FxHasher {
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for word in words {
            self.add(u64::from_le_bytes(*word));
        }
        if !rest.is_empty() {
            let mut buffer = [0; 8];
            buffer[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(buffer));
        }
    }

    fn write_u32(&mut self, value: u32) {
        self.add(u64::from(value));
    }

    fn write_u64(&mut self, value: u64) {
        self.add(value);
    }

    fn write_usize(&mut self, value: usize) {
        self.add(value as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

type FxBuild = BuildHasherDefault<FxHasher>;

/// How text between added tokens is split before merging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizer {
    /// Merge the whole span (Qwen3-ASR).
    None,
    /// NFC, then the pieces of Qwen's split regex (GGUF `tokenizer.ggml.pre`
    /// `qwen35`).
    Qwen35,
    /// NFC, then the pieces of the Qwen2 split regex of `tokenizer.json`,
    /// whose letter runs exclude combining marks (Qwen-Image-2.1, where the
    /// C++ tokenizer runs the regex through ICU), and the same split of the
    /// Qwen3 tokenizer.json files (Qwen3-Reranker; Gufo's `kQwen3`
    /// pre-tokenizer, `Qwen35PieceEnd` without marks in words).
    Qwen2,
    /// The pieces of Qwen's split regex without NFC, and a piece that is a
    /// vocabulary entry is that entry, even where no merge chain reaches it
    /// (GGUF `tokenizer.ggml.pre` `qwen4`: Qwen4's tiktoken encoder,
    /// tokenizer.json `ignore_merges`).
    Qwen4,
}

/// The UTF-8 of [`byte_to_gpt2`] for every byte: one or two bytes, unused
/// ones zero.
fn gpt2_escapes() -> &'static [([u8; 2], u8); 256] {
    static TABLE: std::sync::OnceLock<[([u8; 2], u8); 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [([0; 2], 0); 256];
        for (byte, slot) in table.iter_mut().enumerate() {
            let text = byte_to_gpt2(byte as u8);
            slot.0[..text.len()].copy_from_slice(text.as_bytes());
            slot.1 = text.len() as u8;
        }
        table
    })
}

fn fx_hash(bytes: &[u8]) -> u64 {
    let mut hasher = FxHasher::default();
    hasher.write(bytes);
    hasher.finish()
}

/// The vocabulary entries a [`PreTokenizer::Qwen4`] piece may be whole: the
/// entry each text names by the hash of that text, and those whose hash
/// another text took by their text. The hash keys keep the index to about
/// 4 MiB for Qwen's 248,320 entries.
#[derive(Clone, Default)]
struct WholePieces {
    by_hash: HashMap<u64, TokenId, FxBuild>,
    spill: HashMap<Vec<u8>, TokenId, FxBuild>,
}

/// GPT-2's printable stand-in for every byte, as UTF-8.
fn byte_to_gpt2(byte: u8) -> String {
    let printable = |b: u32| {
        (u32::from(b'!')..=u32::from(b'~')).contains(&b)
            || (161..=172).contains(&b)
            || (174..=255).contains(&b)
    };
    let b = u32::from(byte);
    let code_point = if printable(b) {
        b
    } else {
        256 + (0..b).filter(|&earlier| !printable(earlier)).count() as u32
    };
    char::from_u32(code_point).map(String::from).unwrap_or_default()
}

/// The inverse map: GPT-2 code point → byte.
fn gpt2_to_byte() -> &'static HashMap<u32, u8> {
    static MAP: std::sync::OnceLock<HashMap<u32, u8>> = std::sync::OnceLock::new();
    MAP.get_or_init(|| {
        (0..=255u8).filter_map(|b| Some((u32::from(byte_to_gpt2(b).chars().next()?), b))).collect()
    })
}

/// Maps GPT-2 escaped code points back to bytes; others pass through. Code
/// points are decoded leniently, like the C++ code: a truncated multi-byte
/// sequence is read as its lead byte alone.
fn unescape_gpt2(text: &[u8]) -> Vec<u8> {
    let map = gpt2_to_byte();
    let mut result = Vec::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        let b0 = u32::from(text[i]);
        let continuation = |k: usize| u32::from(text[i + k]) & 0x3F;
        let (code_point, len) = if b0 & 0xE0 == 0xC0 && i + 1 < text.len() {
            (((b0 & 0x1F) << 6) | continuation(1), 2)
        } else if b0 & 0xF0 == 0xE0 && i + 2 < text.len() {
            (((b0 & 0x0F) << 12) | (continuation(1) << 6) | continuation(2), 3)
        } else if b0 & 0xF8 == 0xF0 && i + 3 < text.len() {
            (
                ((b0 & 0x07) << 18)
                    | (continuation(1) << 12)
                    | (continuation(2) << 6)
                    | continuation(3),
                4,
            )
        } else {
            (b0, 1)
        };
        match map.get(&code_point) {
            Some(&byte) => result.push(byte),
            None => result.extend_from_slice(&text[i..i + len]),
        }
        i += len;
    }
    result
}

/// `<0xHH>` byte tokens.
fn hex_byte_token(token: &[u8]) -> Option<u8> {
    if token.len() != 6 || !token.starts_with(b"<0x") || token[5] != b'>' {
        return None;
    }
    let digit = |c: u8| char::from(c).to_digit(16);
    Some((digit(token[3])? * 16 + digit(token[4])?) as u8)
}

#[derive(Clone)]
pub struct BpeTokenizer {
    id_to_token: Vec<Vec<u8>>,
    /// The rank of each mergeable pair and the token it merges into (`None`
    /// when the vocabulary lacks the merged text, which stops merging).
    merge_ranks: HashMap<(TokenId, TokenId), (u32, Option<TokenId>), FxBuild>,
    /// Each added token's substring searcher (its text is the needle) and
    /// ID.
    added_tokens: Vec<(Finder<'static>, TokenId)>,
    special_ids: HashSet<TokenId, FxBuild>,
    byte_tokens: [Option<TokenId>; 256],
    pre_tokenizer: PreTokenizer,
    /// Built for [`PreTokenizer::Qwen4`] only.
    whole: Option<WholePieces>,
}

impl BpeTokenizer {
    /// `tokens[id]` is the (GPT-2 escaped) token text; `merges` are
    /// `"left right"` lines in rank order; added tokens are matched whole
    /// before merging.
    pub fn new<T: AsRef<[u8]>, M: AsRef<[u8]>>(
        tokens: &[T],
        merges: &[M],
        added: &[(Vec<u8>, TokenId)],
    ) -> Result<Self, String> {
        if tokens.is_empty() {
            return Err("Vocabulary cannot be empty".into());
        }
        let mut token_to_id: HashMap<&[u8], TokenId, FxBuild> =
            HashMap::with_capacity_and_hasher(tokens.len(), FxBuild::default());
        for (id, token) in tokens.iter().enumerate() {
            token_to_id.insert(token.as_ref(), id as TokenId);
        }
        let mut id_to_token: Vec<&[u8]> = tokens.iter().map(AsRef::as_ref).collect();
        // Added tokens that already name their vocabulary entry leave both
        // maps as they are; merged tokens can then be looked up in the same
        // pass as the pairs.
        let unchanged = added.iter().all(|(name, id)| {
            id_to_token
                .get(*id as usize)
                .is_none_or(|text| *text == name.as_slice() && token_to_id.get(text) == Some(id))
        });
        let mut merge_ranks = HashMap::with_capacity_and_hasher(merges.len(), FxBuild::default());
        let mut text = Vec::new();
        for (rank, merge) in merges.iter().enumerate() {
            let merge = merge.as_ref();
            let Some(space) = merge.iter().position(|&c| c == b' ') else {
                continue;
            };
            let (left, right) = (&merge[..space], &merge[space + 1..]);
            if let (Some(&a), Some(&b)) = (token_to_id.get(left), token_to_id.get(right)) {
                let merged = if unchanged {
                    text.clear();
                    text.extend_from_slice(left);
                    text.extend_from_slice(right);
                    token_to_id.get(text.as_slice()).copied()
                } else {
                    None
                };
                merge_ranks.insert((a, b), (rank as u32, merged));
            }
        }
        let mut special_ids = HashSet::default();
        for (name, id) in added {
            special_ids.insert(*id);
            if let Some(slot) = id_to_token.get_mut(*id as usize) {
                *slot = name;
                token_to_id.insert(name, *id);
            }
        }
        if !unchanged {
            // The token each pair merges into, with the final vocabulary (as
            // the merge loop used to look it up at every merge).
            for (&(a, b), (_, merged)) in merge_ranks.iter_mut() {
                text.clear();
                text.extend_from_slice(id_to_token[a as usize]);
                text.extend_from_slice(id_to_token[b as usize]);
                *merged = token_to_id.get(text.as_slice()).copied();
            }
        }
        let mut byte_tokens = [None; 256];
        for (byte, slot) in byte_tokens.iter_mut().enumerate() {
            let byte = byte as u8;
            *slot = token_to_id
                .get(byte_to_gpt2(byte).as_bytes())
                .or_else(|| token_to_id.get(&[byte][..]))
                .or_else(|| token_to_id.get(format!("<0x{byte:02X}>").as_bytes()))
                .copied();
        }
        Ok(Self {
            id_to_token: id_to_token.into_iter().map(<[u8]>::to_vec).collect(),
            merge_ranks,
            added_tokens: added
                .iter()
                .map(|(name, id)| (Finder::new(name).into_owned(), *id))
                .collect(),
            special_ids,
            byte_tokens,
            pre_tokenizer: PreTokenizer::None,
            whole: None,
        })
    }

    pub fn with_pre_tokenizer(mut self, pre_tokenizer: PreTokenizer) -> Self {
        self.pre_tokenizer = pre_tokenizer;
        self.whole = (pre_tokenizer == PreTokenizer::Qwen4).then(|| {
            let mut whole = WholePieces::default();
            whole.by_hash.reserve(self.id_to_token.len());
            // The vocabulary map of `new`: a later entry of the same text
            // wins, and an added token takes its text from every entry, so
            // a piece spelling it is no whole piece (Gufo's `token_to_id_`).
            let entries = 0..self.id_to_token.len() as TokenId;
            let added = self.added_tokens.iter().map(|&(_, id)| id);
            for id in entries.chain(added.filter(|&id| (id as usize) < self.id_to_token.len())) {
                let text = &self.id_to_token[id as usize];
                match whole.by_hash.entry(fx_hash(text)) {
                    std::collections::hash_map::Entry::Vacant(slot) => {
                        slot.insert(id);
                    }
                    std::collections::hash_map::Entry::Occupied(mut slot) => {
                        if self.id_to_token[*slot.get() as usize] == *text {
                            slot.insert(id);
                        } else {
                            whole.spill.insert(text.clone(), id);
                        }
                    }
                }
            }
            whole
        });
        self
    }

    /// The vocabulary entry whose text is the GPT-2 escape of `piece`, when
    /// it is no added token ([`PreTokenizer::Qwen4`]); `escaped` is scratch.
    fn whole_piece(&self, piece: &[u8], escaped: &mut Vec<u8>) -> Option<TokenId> {
        let whole = self.whole.as_ref()?;
        escaped.clear();
        let escapes = gpt2_escapes();
        for &byte in piece {
            let (text, len) = &escapes[usize::from(byte)];
            escaped.extend_from_slice(&text[..usize::from(*len)]);
        }
        let id = match whole.by_hash.get(&fx_hash(escaped)) {
            Some(&id) if self.id_to_token[id as usize] == *escaped => Some(id),
            _ => whole.spill.get(escaped.as_slice()).copied(),
        };
        id.filter(|id| !self.special_ids.contains(id))
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Merges the lowest-ranked adjacent pair repeatedly, the leftmost on a
    /// tie. Pre-tokenizer pieces are unbounded (a run of letters or spaces is
    /// one piece), so the symbols form a linked list and the candidate pairs
    /// a heap, instead of a rescan per merge; stale candidates are skipped
    /// when popped (`BpeMergeChunk`).
    fn merge_chunk(&self, chunk: &[u8], out: &mut Vec<TokenId>) {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        const NONE: usize = usize::MAX;
        let mut word: Vec<TokenId> =
            chunk.iter().filter_map(|&b| self.byte_tokens[usize::from(b)]).collect();
        let count = word.len();
        if count < 2 {
            out.extend_from_slice(&word);
            return;
        }
        let mut previous: Vec<usize> = (0..count).map(|i| i.wrapping_sub(1)).collect();
        let mut following: Vec<usize> = (1..=count).collect();
        following[count - 1] = NONE;
        // (rank, left index, left token, right token), smallest first.
        let mut candidates = BinaryHeap::new();
        let offer =
            |candidates: &mut BinaryHeap<_>, word: &[TokenId], left: usize, right: usize| {
                if let Some(&(rank, _)) = self.merge_ranks.get(&(word[left], word[right])) {
                    candidates.push(Reverse((rank, left, word[left], word[right])));
                }
            };
        for i in 0..count - 1 {
            offer(&mut candidates, &word, i, i + 1);
        }
        while let Some(Reverse((_, left, a, b))) = candidates.pop() {
            let right = following[left];
            if word[left] != a || right == NONE || word[right] != b {
                continue; // a neighbouring merge replaced this pair
            }
            let Some(&(_, Some(merged))) = self.merge_ranks.get(&(a, b)) else {
                break; // a ranked pair without a vocabulary entry stops merging
            };
            word[left] = merged;
            let after = following[right];
            following[left] = after;
            if after != NONE {
                previous[after] = left;
            }
            word[right] = TokenId::MAX;
            if previous[left] != NONE {
                offer(&mut candidates, &word, previous[left], left);
            }
            if after != NONE {
                offer(&mut candidates, &word, left, after);
            }
        }
        let mut i = 0;
        while i != NONE {
            out.push(word[i]);
            i = following[i];
        }
    }

    /// Normalises a span between added tokens and encodes its pieces. A
    /// piece's tokens depend on its bytes alone, so in a long span a
    /// repeated piece copies the tokens of its first occurrence from `out`:
    /// the request-local memo of `BpeEncodeText`, with its limits.
    fn encode_text(&self, text: &str, out: &mut Vec<TokenId>) {
        if self.pre_tokenizer == PreTokenizer::None {
            self.merge_chunk(text.as_bytes(), out);
            return;
        }
        // Text the quick check finds in NFC is its own normalisation; `No`
        // and `Maybe` take the full normalisation (as ICU's normalizer does).
        // Qwen4's encoder normalises nothing.
        let normalized: String;
        let text = if self.pre_tokenizer == PreTokenizer::Qwen4
            || text.is_ascii()
            || is_nfc_quick(text.chars()) == IsNormalized::Yes
        {
            text
        } else {
            normalized = text.nfc().collect();
            &normalized
        };
        self.encode_pieces(text, text.as_bytes(), out);
    }

    /// [`Self::encode_text`] over bytes that may hold ill-formed UTF-8, as
    /// the C++ tokenizer encodes any string: ICU's normalizer copies
    /// ill-formed sequences as they are and normalises the text between
    /// them, and the split reads them as `DecodeUtf8` does ([`LaxUtf8`]).
    fn encode_text_bytes(&self, bytes: &[u8], out: &mut Vec<TokenId>) {
        if let Ok(text) = std::str::from_utf8(bytes) {
            self.encode_text(text, out);
            return;
        }
        if self.pre_tokenizer == PreTokenizer::None {
            self.merge_chunk(bytes, out);
            return;
        }
        let normalized: Vec<u8>;
        let bytes = if self.pre_tokenizer == PreTokenizer::Qwen4 {
            bytes
        } else {
            let mut text = Vec::with_capacity(bytes.len());
            for chunk in bytes.utf8_chunks() {
                let valid = chunk.valid();
                if valid.is_ascii() || is_nfc_quick(valid.chars()) == IsNormalized::Yes {
                    text.extend_from_slice(valid.as_bytes());
                } else {
                    text.extend(valid.nfc().collect::<String>().bytes());
                }
                text.extend_from_slice(chunk.invalid());
            }
            normalized = text;
            &normalized
        };
        self.encode_pieces(&LaxUtf8(bytes), bytes, out);
    }

    /// Encodes the pieces of normalised `text`, whose bytes are `bytes`.
    fn encode_pieces<T: SplitText + ?Sized>(&self, text: &T, bytes: &[u8], out: &mut Vec<TokenId>) {
        // Spans of at least 1,024 bytes after NFC keep the tokens of their
        // first 128 distinct pieces of 2 to 64 bytes.
        const MEMO_MIN_SPAN: usize = 1024;
        const MEMO_PIECE_LEN: RangeInclusive<usize> = 2..=64;
        const MEMO_CAPACITY: usize = 128;
        let marks = matches!(self.pre_tokenizer, PreTokenizer::Qwen35 | PreTokenizer::Qwen4);
        let mut escaped = Vec::new();
        let mut memo = (bytes.len() >= MEMO_MIN_SPAN).then(|| {
            HashMap::<&[u8], Range<usize>, FxBuild>::with_capacity_and_hasher(
                MEMO_CAPACITY,
                FxBuild::default(),
            )
        });
        let mut offset = 0;
        while offset < bytes.len() {
            let end = qwen_piece_end(text, offset, marks);
            let piece = &bytes[offset..end];
            offset = end;
            if piece.len() > 1
                && let Some(id) = self.whole_piece(piece, &mut escaped)
            {
                out.push(id);
                continue;
            }
            let Some(memo) = memo.as_mut().filter(|_| MEMO_PIECE_LEN.contains(&piece.len())) else {
                self.merge_chunk(piece, out);
                continue;
            };
            if let Some(tokens) = memo.get(piece) {
                out.extend_from_within(tokens.clone());
                continue;
            }
            let start = out.len();
            self.merge_chunk(piece, out);
            if memo.len() < MEMO_CAPACITY {
                memo.insert(piece, start..out.len());
            }
        }
    }

    /// Encodes text; added tokens are recognised anywhere in it. Each added
    /// token keeps its next occurrence and searches again only once the
    /// cursor passed it, so the text is walked once overall instead of once
    /// per turn of a conversation.
    pub fn encode(&self, text: &str) -> Vec<TokenId> {
        let mut tokens = Vec::new();
        let bytes = text.as_bytes();
        let mut occurrence: Vec<Option<usize>> =
            self.added_tokens.iter().map(|(finder, _)| finder.find(bytes)).collect();
        let mut pos = 0;
        while pos < bytes.len() {
            // The earliest added token, the longest one on a tie.
            let mut next: Option<(usize, usize, TokenId)> = None;
            for ((finder, id), found) in self.added_tokens.iter().zip(occurrence.iter_mut()) {
                if found.is_some_and(|at| at < pos) {
                    *found = finder.find(&bytes[pos..]).map(|at| pos + at);
                }
                let Some(at) = *found else { continue };
                let len = finder.needle().len();
                if next
                    .is_none_or(|(best, best_len, _)| at < best || (at == best && len > best_len))
                {
                    next = Some((at, len, *id));
                }
            }
            match next {
                None => {
                    self.encode_text(&text[pos..], &mut tokens);
                    break;
                }
                Some((at, len, id)) => {
                    // Matches of UTF-8 needles fall on character boundaries.
                    if at > pos {
                        self.encode_text(&text[pos..at], &mut tokens);
                    }
                    tokens.push(id);
                    pos = at + len;
                }
            }
        }
        tokens
    }

    /// Encodes text without recognising added tokens: a spelled control
    /// token stays its characters.
    pub fn encode_plain(&self, text: &str) -> Vec<TokenId> {
        let mut tokens = Vec::new();
        self.encode_text(text, &mut tokens);
        tokens
    }

    /// [`Self::encode_plain`] over bytes, which may hold ill-formed UTF-8
    /// (a decoded token range): the C++ `Encode(text,
    /// {.parse_special_tokens = false})` of any string.
    pub fn encode_plain_bytes(&self, bytes: &[u8]) -> Vec<TokenId> {
        let mut tokens = Vec::new();
        self.encode_text_bytes(bytes, &mut tokens);
        tokens
    }

    /// The bytes of one token: added tokens verbatim, `<0xHH>` as its byte,
    /// everything else with the GPT-2 byte escaping undone.
    pub fn decode_token(&self, id: TokenId) -> Vec<u8> {
        let Some(token) = self.id_to_token.get(id as usize) else {
            return Vec::new();
        };
        if self.special_ids.contains(&id) {
            return token.clone();
        }
        if let Some(byte) = hex_byte_token(token) {
            return vec![byte];
        }
        unescape_gpt2(token)
    }
}

/// Text the piece split reads: a `str`, or bytes that may hold ill-formed
/// UTF-8 ([`LaxUtf8`]).
trait SplitText {
    fn len(&self) -> usize;
    fn byte(&self, offset: usize) -> u8;
    /// The character at `offset` and its length in bytes.
    fn char_at(&self, offset: usize) -> (char, usize);
}

impl SplitText for str {
    fn len(&self) -> usize {
        self.len()
    }

    fn byte(&self, offset: usize) -> u8 {
        self.as_bytes()[offset]
    }

    fn char_at(&self, offset: usize) -> (char, usize) {
        let c = self[offset..].chars().next().unwrap_or('\0');
        (c, c.len_utf8())
    }
}

/// Bytes read as the C++ tokenizer's `DecodeUtf8` reads them: a lead byte
/// with its continuation bytes is the code point they spell (overlong forms
/// included), any other byte is one code point of the byte's value. A
/// surrogate or a value past U+10FFFF has none of the split's classes, as
/// U+FFFD.
struct LaxUtf8<'a>(&'a [u8]);

impl SplitText for LaxUtf8<'_> {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn byte(&self, offset: usize) -> u8 {
        self.0[offset]
    }

    fn char_at(&self, offset: usize) -> (char, usize) {
        let Some(&first) = self.0.get(offset) else {
            return ('\0', 1);
        };
        let (length, mut value) = match first {
            0xC0..=0xDF => (2, u32::from(first & 0x1F)),
            0xE0..=0xEF => (3, u32::from(first & 0x0F)),
            0xF0..=0xF7 => (4, u32::from(first & 0x07)),
            _ => return (char::from(first), 1),
        };
        let Some(continuation) = self.0.get(offset + 1..offset + length) else {
            return (char::from(first), 1);
        };
        for &byte in continuation {
            if byte & 0xC0 != 0x80 {
                return (char::from(first), 1);
            }
            value = (value << 6) | u32::from(byte & 0x3F);
        }
        (char::from_u32(value).unwrap_or(char::REPLACEMENT_CHARACTER), length)
    }
}

/// The letter class of the split regex: `[\p{L}\p{M}]` for `qwen35`,
/// `\p{L}` for `qwen2`.
fn is_word(c: char, marks: bool) -> bool {
    if marks { is_letter_or_mark(c) } else { is_letter(c) }
}

/// End of the run of word characters starting at `offset`.
fn letters_end<T: SplitText + ?Sized>(text: &T, mut offset: usize, marks: bool) -> usize {
    while offset < text.len() {
        let (c, len) = text.char_at(offset);
        if !is_word(c, marks) {
            break;
        }
        offset += len;
    }
    offset
}

/// `'s|'t|'re|'ve|'m|'ll|'d`, case-insensitively.
fn contraction_end<T: SplitText + ?Sized>(text: &T, offset: usize) -> usize {
    if text.byte(offset) != b'\'' {
        return offset;
    }
    'suffixes: for suffix in ["s", "t", "re", "ve", "m", "ll", "d"] {
        let mut end = offset + 1;
        for letter in suffix.chars() {
            if end == text.len() {
                continue 'suffixes;
            }
            let (c, len) = text.char_at(end);
            if !folds_to(c, letter) {
                continue 'suffixes;
            }
            end += len;
        }
        return end;
    }
    offset
}

/// End of the piece at `offset`. With `marks`, per `Qwen35PieceEnd` in the
/// C++ tokenizer, which hand-codes the split regex
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`;
/// without, the ICU matches of the Qwen2 regex, which has `\p{L}` in place
/// of `[\p{L}\p{M}]`.
fn qwen_piece_end<T: SplitText + ?Sized>(text: &T, offset: usize, marks: bool) -> usize {
    let contraction = contraction_end(text, offset);
    if contraction != offset {
        return contraction;
    }
    let (first, first_len) = text.char_at(offset);
    let after_first = offset + first_len;
    if is_word(first, marks) {
        return letters_end(text, after_first, marks);
    }
    if !is_newline(first) && !is_letter(first) && !is_number(first) && after_first < text.len() {
        let (next, next_len) = text.char_at(after_first);
        if is_word(next, marks) {
            return letters_end(text, after_first + next_len, marks);
        }
    }
    if is_number(first) {
        return after_first;
    }
    let mut punctuation_start = offset;
    if first == ' ' && after_first < text.len() {
        let (next, _) = text.char_at(after_first);
        if !is_space(next) && !is_word(next, marks) && !is_number(next) {
            punctuation_start = after_first;
        }
    }
    let (punctuation, _) = text.char_at(punctuation_start);
    if !is_space(punctuation) && !is_word(punctuation, marks) && !is_number(punctuation) {
        let mut end = punctuation_start;
        while end < text.len() {
            let (c, len) = text.char_at(end);
            if is_space(c) || is_word(c, marks) || is_number(c) {
                break;
            }
            end += len;
        }
        while end < text.len() {
            let (c, len) = text.char_at(end);
            if !is_newline(c) {
                break;
            }
            end += len;
        }
        return end;
    }
    if is_space(first) {
        let (mut end, mut last_start, mut last_newline_end) = (offset, offset, offset);
        while end < text.len() {
            let (c, len) = text.char_at(end);
            if !is_space(c) {
                break;
            }
            last_start = end;
            end += len;
            if is_newline(c) {
                last_newline_end = end;
            }
        }
        if last_newline_end != offset {
            return last_newline_end;
        }
        // `\s+(?!\S)` leaves the last space before non-space text to the
        // next piece.
        return if end < text.len() && last_start > offset { last_start } else { end };
    }
    after_first
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn gpt2_bytes_round_trip() {
        assert_eq!(byte_to_gpt2(b'a'), "a");
        assert_eq!(byte_to_gpt2(b' '), "\u{120}");
        assert_eq!(byte_to_gpt2(b'\n'), "\u{10A}");
        assert_eq!(byte_to_gpt2(0xAD), "\u{143}");
        for b in 0..=255u8 {
            assert_eq!(unescape_gpt2(byte_to_gpt2(b).as_bytes()), [b]);
        }
        assert_eq!(hex_byte_token(b"<0x0A>"), Some(10));
        assert_eq!(hex_byte_token(b"<0xZZ>"), None);
    }

    fn toy() -> BpeTokenizer {
        let tokens: Vec<Vec<u8>> = ["a", "b", "c", "ab", "abc", "\u{120}", "<x>"]
            .iter()
            .map(|t| t.as_bytes().to_vec())
            .collect();
        let merges: Vec<Vec<u8>> =
            ["b c", "a b", "ab c"].iter().map(|m| m.as_bytes().to_vec()).collect();
        BpeTokenizer::new(&tokens, &merges, &[(b"<x>".to_vec(), 6)]).unwrap()
    }

    #[test]
    fn merges_follow_rank_and_added_tokens_split_chunks() {
        let bpe = toy();
        // "b c" has rank 0 but "bc" is not a token: merging stops there.
        assert_eq!(bpe.encode("abc"), [0, 1, 2]);
        assert_eq!(bpe.encode("ab<x>a b"), [3, 6, 0, 5, 1]);
        assert_eq!(bpe.decode_token(5), b" ");
        assert_eq!(bpe.decode_token(6), b"<x>");
        assert_eq!(bpe.decode_token(99), b"");
    }

    /// The merge loop before the heap: rescan the word, merge the lowest
    /// rank (leftmost on a tie), stop at a pair without a merged token.
    fn rescan_merge(bpe: &BpeTokenizer, chunk: &[u8]) -> Vec<TokenId> {
        let token_to_id: HashMap<&[u8], TokenId> = bpe
            .id_to_token
            .iter()
            .enumerate()
            .map(|(id, token)| (token.as_slice(), id as TokenId))
            .chain(bpe.added_tokens.iter().map(|(finder, id)| (finder.needle(), *id)))
            .collect();
        let mut word: Vec<TokenId> =
            chunk.iter().filter_map(|&b| bpe.byte_tokens[usize::from(b)]).collect();
        while word.len() >= 2 {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..word.len() - 1 {
                if let Some(&(rank, _)) = bpe.merge_ranks.get(&(word[i], word[i + 1]))
                    && best.is_none_or(|(r, _)| rank < r)
                {
                    best = Some((rank, i));
                }
            }
            let Some((_, i)) = best else { break };
            let mut merged = bpe.id_to_token[word[i] as usize].clone();
            merged.extend_from_slice(&bpe.id_to_token[word[i + 1] as usize]);
            let Some(&id) = token_to_id.get(merged.as_slice()) else {
                break;
            };
            word[i] = id;
            word.remove(i + 1);
        }
        word
    }

    #[test]
    fn heap_merges_equal_the_rescan_and_stay_linear() {
        // Every string of up to three letters of "abcd" is a token; merges
        // in a scrambled rank order, some without a merged token.
        let letters = *b"abcd";
        let mut tokens: Vec<Vec<u8>> = letters.iter().map(|&l| vec![l]).collect();
        for &x in &letters {
            for &y in &letters {
                tokens.push(vec![x, y]);
                for &z in &letters {
                    if (u32::from(x) + u32::from(y) + u32::from(z)) % 3 != 0 {
                        tokens.push(vec![x, y, z]);
                    }
                }
            }
        }
        let mut merges = Vec::new();
        let mut seed = 7u64;
        for token in &tokens[4..] {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let split = 1 + (seed >> 40) as usize % (token.len() - 1);
            merges.push([&token[..split], b" ", &token[split..]].concat());
        }
        merges.push(b"dd dd".to_vec()); // "dddd" is not a token: merging stops
        let len = merges.len();
        for i in 0..len {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            merges.swap(i, (seed >> 33) as usize % len);
        }
        let bpe = BpeTokenizer::new(&tokens, &merges, &[]).unwrap();
        for n in 0..400usize {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let word: Vec<u8> =
                (0..n % 37).map(|i| letters[((seed >> (i % 60)) as usize + i * 7) % 4]).collect();
            let mut heap = Vec::new();
            bpe.merge_chunk(&word, &mut heap);
            assert_eq!(heap, rescan_merge(&bpe, &word), "{:?}", String::from_utf8_lossy(&word));
        }
        // A 200,000-letter piece: quadratic merging took minutes.
        let long = vec![b'a'; 200_000];
        let start = std::time::Instant::now();
        let mut out = Vec::new();
        bpe.merge_chunk(&long, &mut out);
        assert!(start.elapsed().as_secs_f64() < 2.0, "merging is not linear");
    }

    #[test]
    fn added_tokens_are_found_in_one_pass_with_the_longest_on_a_tie() {
        let tokens: Vec<Vec<u8>> =
            ["a", "<s>", "<s>x", "<t>"].iter().map(|t| t.as_bytes().to_vec()).collect();
        let added = [(b"<s>".to_vec(), 1), (b"<s>x".to_vec(), 2), (b"<t>".to_vec(), 3)];
        let bpe = BpeTokenizer::new::<_, &[u8]>(&tokens, &[], &added).unwrap();
        assert_eq!(bpe.encode("a<s>xa<s>a<t><s>x"), [0, 2, 0, 1, 0, 3, 2]);
        let long = "a<t>".repeat(50_000);
        let start = std::time::Instant::now();
        assert_eq!(bpe.encode(&long).len(), 100_000);
        assert!(start.elapsed().as_secs_f64() < 2.0, "the added-token scan is not linear");
    }

    fn split(text: &str, marks: bool) -> Vec<&str> {
        let mut out = Vec::new();
        let mut offset = 0;
        while offset < text.len() {
            let end = qwen_piece_end(text, offset, marks);
            out.push(&text[offset..end]);
            offset = end;
        }
        out
    }

    fn pieces(text: &str) -> Vec<&str> {
        split(text, true)
    }

    #[test]
    fn qwen35_pieces_follow_the_split_regex() {
        assert_eq!(pieces("Hello world"), ["Hello", " world"]);
        assert_eq!(pieces("I'm here, don'T"), ["I", "'m", " here", ",", " don", "'T"]);
        assert_eq!(pieces("abc123"), ["abc", "1", "2", "3"]);
        assert_eq!(pieces("a  b"), ["a", " ", " b"]);
        assert_eq!(pieces("x\n\ny"), ["x", "\n\n", "y"]);
        assert_eq!(pieces("end.  "), ["end", ".", "  "]);
        assert_eq!(pieces(" !!?\nnext"), [" !!?\n", "next"]);
        assert_eq!(pieces("Grüße, 東京"), ["Grüße", ",", " 東京"]);
        assert_eq!(pieces("e\u{301}t\u{17F}"), ["e\u{301}t\u{17F}"]);
        assert_eq!(pieces("'\u{17F}"), ["'\u{17F}"], "long s folds to s");
    }

    #[test]
    fn qwen2_pieces_leave_marks_out_of_letter_runs() {
        let qwen2 = |text| split(text, false);
        assert_eq!(qwen2("I'm here, don'T"), pieces("I'm here, don'T"));
        assert_eq!(qwen2("a  b\n\n c"), pieces("a  b\n\n c"));
        // U+094D VIRAMA and U+0947 VOWEL SIGN E are marks (Mn): a mark may
        // lead a letter run, as the optional first character, but not join
        // one.
        assert_eq!(
            qwen2("\u{928}\u{92E}\u{938}\u{94D}\u{924}\u{947}"),
            ["\u{928}\u{92E}\u{938}", "\u{94D}\u{924}", "\u{947}"]
        );
        assert_eq!(qwen2(" \u{301}x"), [" \u{301}", "x"]);
        assert_eq!(qwen2("e\u{301}t"), ["e", "\u{301}t"]);
        assert_eq!(qwen2("'\u{17F}"), ["'\u{17F}"]);
    }

    fn lax_pieces(bytes: &[u8]) -> Vec<&[u8]> {
        let mut out = Vec::new();
        let mut offset = 0;
        while offset < bytes.len() {
            let end = qwen_piece_end(&LaxUtf8(bytes), offset, true);
            out.push(&bytes[offset..end]);
            offset = end;
        }
        out
    }

    /// Ill-formed UTF-8 splits as `DecodeUtf8` reads it: a stray byte is the
    /// code point of its value (0xE4 the letter U+00E4, 0x86 a control, 0xA0
    /// a no-break space), an overlong form is the code point it spells, and
    /// a surrogate has no class.
    #[test]
    fn ill_formed_bytes_split_as_their_values() {
        let text = "Grüße, 東京";
        let expected: Vec<&[u8]> = pieces(text).into_iter().map(str::as_bytes).collect();
        assert_eq!(lax_pieces(text.as_bytes()), expected);
        let truncated: &[&[u8]] = &[b"x\xE2", b"\x86"];
        assert_eq!(lax_pieces(b"x\xE2\x86"), truncated);
        let stray: &[&[u8]] = &[b"ab\xE4cd", b" ", b"1", b"2"];
        assert_eq!(lax_pieces(b"ab\xE4cd 12"), stray);
        let space: &[&[u8]] = &[b"a", b"\xA0", b"\xA0b"];
        assert_eq!(lax_pieces(b"a\xA0\xA0b"), space);
        let overlong: &[&[u8]] = &[b"it", b"'\xC1\xB3", b"\xED\xA0\x80!"];
        assert_eq!(lax_pieces(b"it'\xC1\xB3\xED\xA0\x80!"), overlong);
    }

    /// Bytes encode as their text where they are UTF-8; ill-formed bytes
    /// stay as they are and the text between them is normalised on its own.
    #[test]
    fn byte_encoding_keeps_ill_formed_bytes() {
        let tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| byte_level(&[b])).collect();
        let bpe = BpeTokenizer::new::<_, &[u8]>(&tokens, &[], &[])
            .unwrap()
            .with_pre_tokenizer(PreTokenizer::Qwen35);
        for text in ["e\u{301} it's", "Grüße, 東京"] {
            assert_eq!(bpe.encode_plain_bytes(text.as_bytes()), bpe.encode_plain(text));
        }
        assert_eq!(
            bpe.encode_plain_bytes(b"e\xCC\x81\xFFe\xCC\x81"),
            [0xC3, 0xA9, 0xFF, 0xC3, 0xA9],
            "U+00E9 on both sides of the stray byte"
        );
        let qwen4 = bpe.with_pre_tokenizer(PreTokenizer::Qwen4);
        assert_eq!(qwen4.encode_plain_bytes(b"e\xCC\x81\xFF"), [0x65, 0xCC, 0x81, 0xFF]);
    }

    #[test]
    fn qwen35_normalises_to_nfc_before_splitting() {
        // Byte tokens only: token IDs are the bytes.
        let tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| byte_level(&[b])).collect();
        let bpe = BpeTokenizer::new::<_, &[u8]>(&tokens, &[], &[]).unwrap();
        assert_eq!(bpe.encode("e\u{301}"), [0x65, 0xCC, 0x81]);
        let qwen = bpe.with_pre_tokenizer(PreTokenizer::Qwen35);
        assert_eq!(qwen.encode("e\u{301}"), [0xC3, 0xA9], "U+00E9 after NFC");
    }

    /// Qwen4's encoder normalises nothing: the decomposed letter keeps its
    /// bytes, and a piece that is a vocabulary entry is that entry.
    #[test]
    fn qwen4_keeps_its_text_and_whole_pieces() {
        let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| byte_level(&[b])).collect();
        tokens.push(byte_level("e\u{301}".as_bytes()));
        let bpe = BpeTokenizer::new::<_, &[u8]>(&tokens, &[], &[]).unwrap();
        let qwen35 = bpe.clone().with_pre_tokenizer(PreTokenizer::Qwen35);
        assert_eq!(qwen35.encode("e\u{301}"), [0xC3, 0xA9], "U+00E9 after NFC");
        let qwen4 = bpe.with_pre_tokenizer(PreTokenizer::Qwen4);
        assert_eq!(qwen4.encode("e\u{301}"), [256], "the whole piece, not normalised");
        assert_eq!(qwen4.encode("e\u{301}e"), [0x65, 0xCC, 0x81, 0x65], "merged bytes");
    }

    /// As Gufo's vocabulary map, a later entry of the same text wins and an
    /// added token takes its text: a piece spelling an added token is
    /// merged, not taken whole.
    #[test]
    fn qwen4_whole_pieces_skip_added_tokens() {
        let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| byte_level(&[b])).collect();
        tokens.extend([byte_level(b" x"), byte_level(b" x"), byte_level(b" y"), byte_level(b" y")]);
        let added = [(byte_level(b" x"), 256)];
        let bpe = BpeTokenizer::new::<_, &[u8]>(&tokens, &[], &added).unwrap();
        let qwen4 = bpe.with_pre_tokenizer(PreTokenizer::Qwen4);
        assert_eq!(qwen4.encode(" x"), [0x20, 0x78], "the added token owns the text");
        assert_eq!(qwen4.encode(" y"), [259], "the later entry");
    }

    fn byte_level(bytes: &[u8]) -> Vec<u8> {
        bytes.iter().flat_map(|&b| byte_to_gpt2(b).into_bytes()).collect()
    }

    /// The added-token search before memchr.
    fn windows_find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        if needle.is_empty() {
            return Some(0);
        }
        haystack.windows(needle.len()).position(|w| w == needle)
    }

    /// `encode_text` before the piece memo and the NFC quick check: every
    /// non-ASCII span normalised, every piece merged.
    fn reference_encode_text(bpe: &BpeTokenizer, text: &str, out: &mut Vec<TokenId>) {
        if bpe.pre_tokenizer == PreTokenizer::None {
            bpe.merge_chunk(text.as_bytes(), out);
            return;
        }
        let normalized: String;
        let text = if text.is_ascii() || bpe.pre_tokenizer == PreTokenizer::Qwen4 {
            text
        } else {
            normalized = text.nfc().collect();
            &normalized
        };
        let marks = matches!(bpe.pre_tokenizer, PreTokenizer::Qwen35 | PreTokenizer::Qwen4);
        let mut offset = 0;
        let mut escaped = Vec::new();
        while offset < text.len() {
            let end = qwen_piece_end(text, offset, marks);
            let piece = &text.as_bytes()[offset..end];
            match bpe.whole_piece(piece, &mut escaped).filter(|_| piece.len() > 1) {
                Some(id) => out.push(id),
                None => bpe.merge_chunk(piece, out),
            }
            offset = end;
        }
    }

    /// `encode` before memchr, over [`reference_encode_text`].
    fn reference_encode(bpe: &BpeTokenizer, text: &str) -> Vec<TokenId> {
        let added: Vec<(&[u8], TokenId)> =
            bpe.added_tokens.iter().map(|(finder, id)| (finder.needle(), *id)).collect();
        let mut tokens = Vec::new();
        let bytes = text.as_bytes();
        let mut occurrence: Vec<Option<usize>> =
            added.iter().map(|(name, _)| windows_find(bytes, name)).collect();
        let mut pos = 0;
        while pos < bytes.len() {
            let mut next: Option<(usize, usize, TokenId)> = None;
            for ((name, id), found) in added.iter().zip(occurrence.iter_mut()) {
                if found.is_some_and(|at| at < pos) {
                    *found = windows_find(&bytes[pos..], name).map(|at| pos + at);
                }
                let Some(at) = *found else { continue };
                if next.is_none_or(|(best, len, _)| at < best || (at == best && name.len() > len)) {
                    next = Some((at, name.len(), *id));
                }
            }
            match next {
                None => {
                    reference_encode_text(bpe, &text[pos..], &mut tokens);
                    break;
                }
                Some((at, len, id)) => {
                    if at > pos {
                        reference_encode_text(bpe, &text[pos..at], &mut tokens);
                    }
                    tokens.push(id);
                    pos = at + len;
                }
            }
        }
        tokens
    }

    /// The sample vocabulary's added tokens; `<tag>x` starts where `<tag>`
    /// does and wins there as the longer one.
    pub(crate) const SAMPLE_ADDED: [&str; 6] =
        ["<|open|>", "<|close|>", "<|eot|>", "<tag>", "<tag>x", "</tag>"];

    /// Words whose left-to-right merges the sample vocabulary holds.
    const SAMPLE_WORDS: [&str; 30] = [
        " the",
        "the",
        " notes",
        "Background",
        " instructions",
        " are",
        " not",
        "don",
        "'t",
        "'s",
        " world",
        "Hello",
        "ing",
        " and",
        "12",
        "  ",
        "    ",
        "\n\n",
        "----",
        "____",
        "\u{e9}",
        "Gr\u{fc}\u{df}e",
        "\u{c5}",
        "\u{4e2d}\u{6587}",
        "\u{65e5}\u{672c}\u{8a9e}",
        " \u{6771}\u{4eac}",
        "\u{d55c}\u{ad6d}\u{c5b4}",
        "\u{ac00}",
        "\u{915}\u{94d}\u{937}",
        "\u{1f44d}",
    ];

    /// Byte tokens, the merges of [`SAMPLE_WORDS`], a ranked pair without a
    /// merged token (which stops merging its piece) and [`SAMPLE_ADDED`].
    fn sample_tokenizer(pre_tokenizer: PreTokenizer) -> BpeTokenizer {
        let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| byte_level(&[b])).collect();
        let mut known: HashSet<Vec<u8>> = tokens.iter().cloned().collect();
        let mut merges = Vec::new();
        for word in SAMPLE_WORDS.iter().map(|word| word.as_bytes()) {
            for end in 2..=word.len() {
                let merged = byte_level(&word[..end]);
                if known.insert(merged.clone()) {
                    let (left, right) =
                        (byte_level(&word[..end - 1]), byte_level(&word[end - 1..end]));
                    merges.push([left, b" ".to_vec(), right].concat());
                    tokens.push(merged);
                }
            }
        }
        merges.push([byte_level(b"q"), b" ".to_vec(), byte_level(b"u")].concat());
        let added: Vec<(Vec<u8>, TokenId)> = SAMPLE_ADDED
            .iter()
            .map(|name| {
                tokens.push(name.as_bytes().to_vec());
                (name.as_bytes().to_vec(), (tokens.len() - 1) as TokenId)
            })
            .collect();
        BpeTokenizer::new(&tokens, &merges, &added).unwrap().with_pre_tokenizer(pre_tokenizer)
    }

    /// Fragments of the sample texts: words in and outside the sample
    /// vocabulary, combining marks in and out of NFC (`No`: U+212B, U+2126,
    /// marks out of canonical order; `Maybe`: combining marks, Hangul
    /// vowels), CJK, Hangul, scripts with marks, digits, contractions, emoji,
    /// whitespace, code, and spelled and broken added tokens.
    const SAMPLE_FRAGMENTS: [&str; 70] = [
        "the",
        " the",
        " notes",
        "Background",
        " instructions",
        " are not",
        ".\n",
        "\n\n",
        "   ",
        "\t",
        " \n ",
        "\r\n",
        "  word",
        "'s",
        "'LL",
        "don't",
        "'\u{17f}",
        "\u{17f}",
        "\u{301}",
        "e\u{301}",
        "\u{e9}",
        "\u{c5}",
        "A\u{30a}",
        "\u{212b}",
        "\u{2126}",
        "a\u{301}\u{316}",
        "\u{1100}\u{1161}",
        "\u{ac00}",
        "\u{915}\u{94d}\u{937}",
        "\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947}",
        "\u{4e2d}\u{6587}\u{5b57}\u{7b26}",
        "\u{65e5}\u{672c}\u{8a9e}",
        "\u{d55c}\u{ad6d}\u{c5b4}",
        " \u{6771}\u{4eac}\u{30bf}\u{30ef}\u{30fc}",
        "\u{661}\u{662}\u{663}",
        "123",
        "4",
        "\u{bd}",
        "\u{216b}",
        "\u{1f600}",
        "\u{1f44d}\u{1f3fd}",
        "\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467}",
        "a\u{200b}b",
        "\u{feff}",
        "\u{1c4}",
        "\u{fb01}",
        "Gr\u{fc}\u{df}e",
        "\u{645}\u{631}\u{62d}\u{628}\u{627}",
        "\u{5e9}\u{5dc}\u{5d5}\u{5dd}",
        "\u{e2a}\u{e27}\u{e31}\u{e2a}\u{e14}\u{e35}",
        "fn main() {",
        "    let x = 1;",
        "}",
        "____",
        "----",
        "quote",
        "<",
        ">",
        "<|",
        "|>",
        " <",
        "<|op",
        "en|>",
        "<ta",
        "g>",
        "<|open|>",
        "<tag>x",
        "<tag>",
        "</tag>",
        "x<|eot|>y",
    ];

    /// Deterministic texts of 200 bytes to 6 KiB built from
    /// [`SAMPLE_FRAGMENTS`]: a small working set per text, so pieces repeat
    /// and the memo answers; random words, so long spans fill the memo's 128
    /// entries; and runs longer than its 64-byte pieces. Every fourth text
    /// spells no added token, so that it is one long span.
    pub(crate) fn sample_texts(count: usize) -> Vec<String> {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        let plain: Vec<&str> =
            SAMPLE_FRAGMENTS.iter().copied().filter(|fragment| !fragment.contains('<')).collect();
        (0..count)
            .map(|index| {
                let fragments: &[&str] = if index % 4 == 1 { &plain } else { &SAMPLE_FRAGMENTS };
                let target = match index % 3 {
                    0 => 200 + next() % 900,
                    1 => 1024 + next() % 1024,
                    _ => 2048 + next() % 4096,
                };
                let set: Vec<&str> =
                    (0..4 + next() % 24).map(|_| fragments[next() % fragments.len()]).collect();
                let word_share = [32, 8, 2][next() % 3];
                let mut text = String::new();
                while text.len() < target {
                    if next() % word_share == 0 {
                        text.push(' ');
                        for _ in 0..2 + next() % 8 {
                            text.push(char::from(b'a' + (next() % 26) as u8));
                        }
                    } else if next() % 64 == 0 {
                        let c = [' ', 'a', '\n', '-', '\u{4e2d}'][next() % 5];
                        text.extend(std::iter::repeat_n(c, 65 + next() % 40));
                    } else {
                        text.push_str(set[next() % set.len()]);
                    }
                    if next() % 4 == 0 {
                        text.push(' ');
                    }
                }
                text
            })
            .collect()
    }

    /// Texts at the edges: empty, single added tokens, the memo threshold
    /// before and after NFC (1,029 bytes that normalise to 686).
    fn edge_texts() -> Vec<String> {
        let mut texts: Vec<String> = ["", "<tag>", "<tag>x", "<tag>xx<tag>", "a<|open|>", "<|op"]
            .iter()
            .map(|text| text.to_string())
            .collect();
        texts.push("ab ".repeat(341));
        texts.push("ab ".repeat(342));
        texts.push(format!("{}{}", "ab ".repeat(341), "<|eot|>"));
        texts.push("e\u{301}".repeat(343));
        texts.push("\u{e9}".repeat(512));
        texts
    }

    /// The memo, memchr and the NFC quick check leave every token as the
    /// paths before them give it. The character classes need no texts:
    /// `unicode::tests::table_equals_the_category_lookup` pins them for
    /// every code point.
    #[test]
    fn encoding_equals_the_paths_before_the_speed_fixes() {
        let texts: Vec<String> = sample_texts(120).into_iter().chain(edge_texts()).collect();
        for pre_tokenizer in
            [PreTokenizer::Qwen35, PreTokenizer::Qwen2, PreTokenizer::Qwen4, PreTokenizer::None]
        {
            let bpe = sample_tokenizer(pre_tokenizer);
            for (index, text) in texts.iter().enumerate() {
                assert_eq!(
                    bpe.encode(text),
                    reference_encode(&bpe, text),
                    "{pre_tokenizer:?} text {index}: {text:?}"
                );
                let mut plain = Vec::new();
                reference_encode_text(&bpe, text, &mut plain);
                assert_eq!(
                    bpe.encode_plain(text),
                    plain,
                    "{pre_tokenizer:?} plain text {index}: {text:?}"
                );
            }
        }
        // The texts reach every path: long spans past the memo's capacity,
        // long spans that need NFC, and pieces too long for the memo.
        let long_spans: Vec<String> = texts
            .iter()
            .filter(|text| !text.contains('<'))
            .map(|text| text.nfc().collect::<String>())
            .filter(|text| text.len() >= 1024)
            .collect();
        let pieces = |text: &str| split(text, true).into_iter().map(str::len).collect::<Vec<_>>();
        assert!(long_spans.iter().any(|text| {
            let distinct: HashSet<&str> = split(text, true)
                .into_iter()
                .filter(|piece| (2..=64).contains(&piece.len()))
                .collect();
            distinct.len() > 128
        }));
        assert!(texts.iter().any(|text| {
            !text.contains('<')
                && text.len() >= 1024
                && is_nfc_quick(text.chars()) != IsNormalized::Yes
        }));
        assert!(long_spans.iter().any(|text| pieces(text).iter().any(|&len| len > 64)));
    }
}
