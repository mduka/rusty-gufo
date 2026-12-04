//! Gemma SentencePiece-style BPE tokenizer for EmbeddingGemma 2
//! (`tokenizer.cpp`, `tokenizer_loader.cpp`). It reproduces the Hugging Face
//! `tokenizers` output for `<model_dir>/tokenizer.json`. Special tokens in
//! the text match first, longest match wins. In the remaining text, every
//! space becomes U+2581 and the whole string merges as one BPE word. Bytes of
//! characters missing from the vocabulary fall back to `<0xXX>` tokens. When
//! requested, `<bos>` and `<eos>` wrap the result.
//!
//! The file is read by gufo-tokenizer-json, as Gufo 0.38.1 reads it. Only the
//! configuration shipped with the checkpoint is accepted. Any other
//! normalizer, pre-tokenizer, model option, or post-processor is an error.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::io::Read;
use std::path::Path;

use gufo_tokenizer_json::ParseError;

const MAXIMUM_TOKENIZER_BYTES: u64 = 512 << 20;
const MAXIMUM_TOKEN_ID: u32 = 1 << 24;

/// U+2581 LOWER ONE EIGHTH BLOCK, the replacement for every ASCII space.
const SPACE_SYMBOL: &[u8] = "\u{2581}".as_bytes();

/// FxHash's word mixing for the vocabulary and merge tables: their keys are
/// short byte strings and pairs of IDs, for which SipHash would cost more
/// than the lookup.
#[derive(Default, Clone, Copy)]
struct FastHasher(u64);

impl FastHasher {
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for FastHasher {
    fn finish(&self) -> u64 {
        // The multiply leaves the low bits, which pick the bucket, weak;
        // fold the high ones in.
        let mut hash = self.0;
        hash ^= hash >> 33;
        hash = hash.wrapping_mul(0xff51_afd7_ed55_8ccd);
        hash ^ (hash >> 33)
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.add(u64::from_le_bytes(word));
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.add(u64::from(value));
    }

    fn write_u64(&mut self, value: u64) {
        self.add(value);
    }

    fn write_usize(&mut self, value: usize) {
        self.add(value as u64);
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

#[derive(Debug, Clone, Copy)]
struct Merge {
    rank: u32,
    new_id: u32,
}

struct AddedToken {
    content: Vec<u8>,
    id: u32,
}

pub struct Tokenizer {
    vocab_size: usize,
    ids: FastMap<Box<[u8]>, u32>,
    merges: FastMap<u64, Merge>,
    /// Longest first.
    added: Vec<AddedToken>,
    added_first_byte: [bool; 256],
    byte_tokens: [u32; 256],
    max_token_bytes: usize,
    prefix_ids: Vec<u32>,
    suffix_ids: Vec<u32>,
}

fn pair_key(left: u32, right: u32) -> u64 {
    (u64::from(left) << 32) | u64::from(right)
}

/// UTF-8 sequence length of the character at `text[pos]`, or 1 for invalid
/// bytes so that they fall back to a byte token each.
fn utf8_char_length(text: &[u8], pos: usize) -> usize {
    let lead = text[pos];
    if lead < 0x80 {
        return 1;
    }
    let (length, mut code, minimum) = match lead {
        0xC2..=0xDF => (2, u32::from(lead & 0x1F), 0x80),
        0xE0..=0xEF => (3, u32::from(lead & 0x0F), 0x800),
        0xF0..=0xF4 => (4, u32::from(lead & 0x07), 0x10000),
        _ => return 1,
    };
    if pos + length > text.len() {
        return 1;
    }
    for &next in &text[pos + 1..pos + length] {
        if next & 0xC0 != 0x80 {
            return 1;
        }
        code = (code << 6) | u32::from(next & 0x3F);
    }
    if code < minimum || code > 0x10FFFF || (0xD800..=0xDFFF).contains(&code) {
        return 1;
    }
    length
}

#[derive(Clone, Copy)]
struct Symbol {
    id: u32,
    prev: i32,
    next: i32,
    alive: bool,
}

/// A candidate merge. The heap pops the smallest rank first, then the
/// leftmost position; entries with equal keys describe the same merge.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct PendingMerge {
    rank: u32,
    position: u32,
    new_id: u32,
    // The pair this entry was queued for. Comparing it on pop detects stale
    // entries cheaply.
    left_id: u32,
    right_id: u32,
}

impl Tokenizer {
    /// Reads and validates `<model_dir>/tokenizer.json`; the error describes
    /// the problem.
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        load(model_dir)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Longest vocabulary entry in bytes of normalized text. No token covers
    /// more, so a text needs at least `size / max_token_bytes()` tokens.
    pub fn max_token_bytes(&self) -> usize {
        self.max_token_bytes
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.ids.get(token.as_bytes()).copied()
    }

    /// `EncodeTruncated`: encodes like `encode(text, true)`, then drops the
    /// content tokens past `max_tokens`, keeping the `<bos>` and `<eos>`
    /// markers. A result that already fits, or a limit too small for the
    /// markers, is returned whole. Only the leading bytes the kept tokens can
    /// need are encoded.
    pub fn encode_truncated(&self, mut text: &[u8], max_tokens: usize) -> Vec<u32> {
        let markers = self.prefix_ids.len() + self.suffix_ids.len();
        if max_tokens < markers {
            return self.encode(text, true);
        }
        // The kept tokens span at most max_tokens * max_token_bytes() bytes,
        // since normalization never shortens the text. Encoding twice that
        // keeps the cut, and any merge it changes, far from them while
        // bounding the work.
        if let Some(span) = max_tokens.checked_mul(self.max_token_bytes)
            && self.max_token_bytes != 0
            && text.len() / 2 > span
        {
            text = &text[..2 * span];
        }
        let mut ids = self.encode(text, true);
        if ids.len() <= max_tokens {
            return ids;
        }
        let suffix = self.suffix_ids.len();
        let end = ids.len() - suffix;
        ids.drain(max_tokens - suffix..end);
        ids
    }

    fn find_merge(&self, left: u32, right: u32) -> Option<Merge> {
        self.merges.get(&pair_key(left, right)).copied()
    }

    /// Length of the added token starting at `text[pos]`, with its ID.
    fn match_added_token(&self, text: &[u8], pos: usize) -> Option<(usize, u32)> {
        self.added
            .iter()
            .find(|token| text[pos..].starts_with(&token.content))
            .map(|token| (token.content.len(), token.id))
    }

    fn encode_segment(&self, text: &[u8], out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        // Normalizer: every ASCII space becomes U+2581. The pre-tokenizer
        // then finds no space to split on, so the segment is a single BPE
        // word.
        let mut word = Vec::with_capacity(text.len() + text.len() / 4);
        for &c in text {
            if c == b' ' {
                word.extend_from_slice(SPACE_SYMBOL);
            } else {
                word.push(c);
            }
        }

        let mut symbols: Vec<Symbol> = Vec::with_capacity(word.len());
        let add_symbol = |symbols: &mut Vec<Symbol>, id: u32| {
            let index = symbols.len() as i32;
            if let Some(last) = symbols.last_mut() {
                last.next = index;
            }
            symbols.push(Symbol {
                id,
                prev: index - 1,
                next: -1,
                alive: true,
            });
        };
        let mut i = 0;
        while i < word.len() {
            let length = utf8_char_length(&word, i);
            let piece = &word[i..i + length];
            i += length;
            if let Some(&id) = self.ids.get(piece) {
                add_symbol(&mut symbols, id);
                continue;
            }
            for &byte in piece {
                add_symbol(&mut symbols, self.byte_tokens[usize::from(byte)]);
            }
        }

        // Linked-list BPE. A heap holds candidate merges ordered by rank,
        // then position. Popping detects stale entries.
        let mut heap = BinaryHeap::with_capacity(symbols.len());
        for (index, pair) in symbols.windows(2).enumerate() {
            if let Some(merge) = self.find_merge(pair[0].id, pair[1].id) {
                heap.push(Reverse(PendingMerge {
                    rank: merge.rank,
                    position: index as u32,
                    new_id: merge.new_id,
                    left_id: pair[0].id,
                    right_id: pair[1].id,
                }));
            }
        }
        while let Some(Reverse(top)) = heap.pop() {
            let position = top.position as usize;
            let left = symbols[position];
            if !left.alive || left.next < 0 {
                continue;
            }
            let right_index = left.next as usize;
            let right = symbols[right_index];
            if left.id != top.left_id || right.id != top.right_id {
                // The neighbours changed. The entry is still usable only if
                // the new pair merges into the same token.
                match self.find_merge(left.id, right.id) {
                    Some(current) if current.new_id == top.new_id => {}
                    _ => continue,
                }
            }
            symbols[position].id = top.new_id;
            symbols[position].next = right.next;
            symbols[right_index].alive = false;
            if right.next >= 0 {
                symbols[right.next as usize].prev = top.position as i32;
            }
            let left = symbols[position];
            if left.prev >= 0 {
                let before = symbols[left.prev as usize];
                if let Some(merge) = self.find_merge(before.id, left.id) {
                    heap.push(Reverse(PendingMerge {
                        rank: merge.rank,
                        position: left.prev as u32,
                        new_id: merge.new_id,
                        left_id: before.id,
                        right_id: left.id,
                    }));
                }
            }
            if left.next >= 0 {
                let after = symbols[left.next as usize];
                if let Some(merge) = self.find_merge(left.id, after.id) {
                    heap.push(Reverse(PendingMerge {
                        rank: merge.rank,
                        position: top.position,
                        new_id: merge.new_id,
                        left_id: left.id,
                        right_id: after.id,
                    }));
                }
            }
        }
        out.extend(symbols.iter().filter(|s| s.alive).map(|s| s.id));
    }

    /// Encodes UTF-8 `text`. `add_special_tokens` wraps the IDs with the
    /// post-processor template (`<bos>` ... `<eos>`). Special tokens that
    /// appear in the text itself are always recognized. Invalid UTF-8 never
    /// fails, and the offending bytes fall back to byte tokens.
    pub fn encode(&self, text: &[u8], add_special_tokens: bool) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 4);
        if add_special_tokens {
            ids.extend_from_slice(&self.prefix_ids);
        }
        // Added (special) tokens match on the raw text, leftmost and longest
        // first. The text between them is encoded as BPE segments.
        let mut segment_start = 0;
        let mut pos = 0;
        while pos < text.len() {
            let matched = if self.added_first_byte[usize::from(text[pos])] {
                self.match_added_token(text, pos)
            } else {
                None
            };
            let Some((length, id)) = matched else {
                pos += 1;
                continue;
            };
            self.encode_segment(&text[segment_start..pos], &mut ids);
            ids.push(id);
            pos += length;
            segment_start = pos;
        }
        self.encode_segment(&text[segment_start..], &mut ids);
        if add_special_tokens {
            ids.extend_from_slice(&self.suffix_ids);
        }
        ids
    }
}

/// `ReadFile`: the whole file, at most 512 MiB.
fn read_file(path: &Path) -> Result<Vec<u8>, String> {
    let size = std::fs::metadata(path)
        .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
        .len();
    if size > MAXIMUM_TOKENIZER_BYTES {
        return Err(format!("unexpectedly large {}", path.display()));
    }
    let mut file =
        std::fs::File::open(path).map_err(|_| format!("cannot open {}", path.display()))?;
    let mut contents = Vec::with_capacity(size as usize);
    file.by_ref()
        .take(size)
        .read_to_end(&mut contents)
        .ok()
        .filter(|&read| read as u64 == size)
        .ok_or_else(|| format!("cannot read {}", path.display()))?;
    Ok(contents)
}

/// `TokenizerLoader::Run`: the file as gufo-tokenizer-json reads it, checked
/// in the C++ loader's order with its messages.
fn load(model_dir: &Path) -> Result<Tokenizer, String> {
    let path = model_dir.join("tokenizer.json");
    let contents = read_file(&path)?;
    let parsed = gufo_tokenizer_json::parse(&contents, MAXIMUM_TOKEN_ID).map_err(|error| {
        let (ParseError::Invalid(message) | ParseError::Internal(message)) = error;
        format!("invalid {}: {message}", path.display())
    })?;
    let meta = &parsed.meta;
    if !meta.truncation_is_null || !meta.padding_is_null {
        return Err("truncation and padding are not supported".into());
    }
    if !meta.has_normalizer
        || meta.normalizer_type != "Replace"
        || meta.normalizer_pattern_string != " "
        || meta.normalizer_content.as_bytes() != SPACE_SYMBOL
    {
        return Err("normalizer must replace ' ' with U+2581".into());
    }
    // With every space replaced, a split on ' ' never fires, so each text
    // segment stays one BPE word.
    if !meta.has_pre_tokenizer
        || meta.pre_tokenizer_type != "Split"
        || meta.pre_tokenizer_pattern_string != " "
        || meta.pre_tokenizer_behavior != "MergedWithPrevious"
        || (meta.has_pre_tokenizer_invert && meta.pre_tokenizer_invert)
    {
        return Err("pre_tokenizer must split on ' ' (MergedWithPrevious)".into());
    }
    if !meta.has_model {
        return Err("model is missing".into());
    }
    if !meta.has_vocab {
        return Err("model.vocab is missing".into());
    }
    if parsed.vocab.is_empty() {
        return Err("model.vocab is empty".into());
    }

    let mut tokens: Vec<Vec<u8>> = Vec::with_capacity(parsed.vocab.len());
    let mut present: Vec<bool> = Vec::with_capacity(parsed.vocab.len());
    for entry in &parsed.vocab {
        let id = entry.id as usize;
        if id >= tokens.len() {
            tokens.resize(id + 1, Vec::new());
            present.resize(tokens.len(), false);
        }
        if present[id] {
            return Err(format!("model.vocab repeats id {id}"));
        }
        present[id] = true;
        tokens[id] = entry.token.as_bytes().to_vec();
    }
    if present.contains(&false) {
        return Err("model.vocab ids are not contiguous".into());
    }

    let mut t = Tokenizer {
        vocab_size: 0,
        ids: FastMap::default(),
        merges: FastMap::default(),
        added: Vec::new(),
        added_first_byte: [false; 256],
        byte_tokens: [0; 256],
        max_token_bytes: 0,
        prefix_ids: Vec::new(),
        suffix_ids: Vec::new(),
    };
    for item in &parsed.added_tokens {
        for (set, flag) in [
            (item.single_word, "single_word"),
            (item.lstrip, "lstrip"),
            (item.rstrip, "rstrip"),
            (item.normalized, "normalized"),
        ] {
            if set {
                return Err(format!("added token option '{flag}' is not supported"));
            }
        }
        let content = item.content.as_bytes();
        let index = item.id as usize;
        if index >= tokens.len() {
            tokens.resize(index + 1, Vec::new());
        }
        if tokens[index].is_empty() {
            tokens[index] = content.to_vec();
        } else if tokens[index] != content {
            return Err(format!(
                "added token '{}' conflicts with vocabulary id {}",
                item.content, item.id
            ));
        }
        t.added.push(AddedToken {
            content: content.to_vec(),
            id: item.id,
        });
    }
    // Stable: tokens of equal length keep their file order.
    t.added.sort_by_key(|token| Reverse(token.content.len()));
    for token in &t.added {
        // gufo-tokenizer-json refuses an empty added token.
        if let Some(&first) = token.content.first() {
            t.added_first_byte[usize::from(first)] = true;
        }
    }

    t.vocab_size = tokens.len();
    t.ids.reserve(tokens.len());
    for (id, token) in tokens.into_iter().enumerate() {
        if token.is_empty() {
            continue;
        }
        t.max_token_bytes = t.max_token_bytes.max(token.len());
        let text = String::from_utf8_lossy(&token).into_owned();
        if t.ids.insert(token.into_boxed_slice(), id as u32).is_some() {
            return Err(format!("duplicate token '{text}' in the vocabulary"));
        }
    }

    if meta.model_type != "BPE" {
        return Err("model.type must be BPE".into());
    }
    if meta.has_dropout && !meta.dropout_is_null {
        return Err("model.dropout is not supported".into());
    }
    if !meta.continuing_subword_prefix.is_empty() {
        return Err("model.continuing_subword_prefix is not supported".into());
    }
    if !meta.end_of_word_suffix.is_empty() {
        return Err("model.end_of_word_suffix is not supported".into());
    }
    if meta.has_ignore_merges && meta.ignore_merges {
        return Err("model.ignore_merges is not supported".into());
    }
    if !meta.has_byte_fallback || !meta.byte_fallback {
        return Err("model.byte_fallback must be true".into());
    }
    // Every non-vocabulary byte becomes a <0xXX> token, so the unknown token
    // is never emitted. Its name must still be valid.
    if meta.has_unk_token
        && !meta.unk_token_is_null
        && !t.ids.contains_key(meta.unk_token.as_bytes())
    {
        return Err("model.unk_token is not in the vocabulary".into());
    }

    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    for byte in 0..256usize {
        let name = [b'<', b'0', b'x', HEX[byte >> 4], HEX[byte & 0xF], b'>'];
        t.byte_tokens[byte] = *t
            .ids
            .get(&name[..])
            .ok_or("the vocabulary lacks the <0xXX> byte-fallback tokens")?;
    }

    if !meta.has_merges {
        return Err("model.merges is missing".into());
    }
    t.merges.reserve(parsed.merges.len());
    let mut joined = Vec::new();
    for (rank, entry) in parsed.merges.iter().enumerate() {
        if entry.was_string {
            return Err(format!(
                "invalid model.merges: entry {rank} is not a pair of strings"
            ));
        }
        joined.clear();
        joined.extend_from_slice(entry.left.as_bytes());
        joined.extend_from_slice(entry.right.as_bytes());
        let (Some(&left), Some(&right), Some(&joined)) = (
            t.ids.get(entry.left.as_bytes()),
            t.ids.get(entry.right.as_bytes()),
            t.ids.get(&joined[..]),
        ) else {
            return Err(format!(
                "model.merges entry {rank} references a token missing from the vocabulary"
            ));
        };
        // A repeated pair keeps its last rank, as in Hugging Face.
        t.merges.insert(
            pair_key(left, right),
            Merge {
                rank: rank as u32,
                new_id: joined,
            },
        );
    }

    if meta.has_post_processor {
        if !meta.post_processor_valid {
            return Err(meta.post_processor_error.clone());
        }
        for (ids, target) in [
            (&parsed.prefix_ids, &mut t.prefix_ids),
            (&parsed.suffix_ids, &mut t.suffix_ids),
        ] {
            for &id in ids {
                if id as usize >= t.vocab_size {
                    return Err("post_processor special token id out of range".into());
                }
                target.push(id);
            }
        }
    }
    Ok(t)
}
