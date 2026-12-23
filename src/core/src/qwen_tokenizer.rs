//! The Qwen3.x text tokenizer from GGUF metadata or a Hugging Face
//! `tokenizer.json`, a port of `QwenTokenizer::CreateFromGguf`
//! (`src/models/qwen/tokenizer.cpp`) and of Gufo v0.40.0's
//! `QwenTokenizer::CreateFromTokenizerJson`
//! (`src/families/qwen/text/tokenizer.cpp`).

use std::collections::HashMap;

use crate::bpe::{BpeTokenizer, PreTokenizer, TokenId};
use crate::gguf::Gguf;
use crate::json::{self, Value};
use crate::json_constraint::{ConstraintVocabulary, Piece};

/// The shared Qwen vocabulary's control tokens, Gufo's `tokenization::k*`
/// (`src/families/qwen/control_tokens/control_tokens.hpp`), for crates that
/// look them up by name.
pub mod control_tokens {
    pub const END_OF_TEXT: &str = "<|endoftext|>";
    pub const IM_START: &str = "<|im_start|>";
    pub const IM_END: &str = "<|im_end|>";
    pub const OBJECT_REF_START: &str = "<|object_ref_start|>";
    pub const OBJECT_REF_END: &str = "<|object_ref_end|>";
    pub const BOX_START: &str = "<|box_start|>";
    pub const BOX_END: &str = "<|box_end|>";
    pub const QUAD_START: &str = "<|quad_start|>";
    pub const QUAD_END: &str = "<|quad_end|>";
    pub const VISION_START: &str = "<|vision_start|>";
    pub const VISION_END: &str = "<|vision_end|>";
    pub const VISION_PAD: &str = "<|vision_pad|>";
    pub const IMAGE_PAD: &str = "<|image_pad|>";
    pub const VIDEO_PAD: &str = "<|video_pad|>";
}

use control_tokens as ct;

/// Added tokens the C++ loader recognises by name, besides every `<|...|>`.
const NAMED_SPECIAL: [&str; 21] = [
    ct::END_OF_TEXT,
    ct::IM_START,
    ct::IM_END,
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
    ct::OBJECT_REF_START,
    ct::OBJECT_REF_END,
    ct::VISION_START,
    ct::VISION_END,
    ct::IMAGE_PAD,
    ct::VIDEO_PAD,
    ct::QUAD_START,
    ct::QUAD_END,
];

fn is_special(token: &[u8]) -> bool {
    NAMED_SPECIAL.iter().any(|s| s.as_bytes() == token)
        || (token.len() >= 4 && token.starts_with(b"<|") && token.ends_with(b"|>"))
}

/// The Qwen3.5 tokenizer.json split, which [`PreTokenizer::Qwen35`]
/// implements after NFC (`kQwen35SplitRegex`).
const QWEN35_SPLIT_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The Qwen3 split, as in Qwen3-Reranker-0.6B's tokenizer.json: words are
/// letters only, which [`PreTokenizer::Qwen2`] implements after NFC
/// (`kQwen3SplitRegex`).
const QWEN3_SPLIT_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The first ID past the token range (`kInvalidTokenId`).
const INVALID_TOKEN_ID: usize = 0xFFFF_FFFF;

/// `IsNullOr`: missing, null or `accepted`.
fn is_null_or(value: Option<&Value>, accepted: impl FnOnce(&Value) -> bool) -> bool {
    value.is_none_or(|value| value.is_null() || accepted(value))
}

/// `IsFalse`: missing, null or `false`.
fn is_false(value: Option<&Value>) -> bool {
    is_null_or(value, |value| value.is_bool() && !value.as_bool(true))
}

/// `HasType`: an object whose `type` is `ty`.
fn has_type(value: &Value, ty: &str) -> bool {
    value.is_object() && value.find("type").is_some_and(|t| t.is_string() && t.str() == ty)
}

/// `IsPlainByteLevel`: the byte-level stage this tokenizer implements, with
/// no prefix space and no GPT-2 split of its own after the Qwen split.
fn is_plain_byte_level(value: &Value) -> bool {
    has_type(value, "ByteLevel")
        && is_false(value.find("add_prefix_space"))
        && is_false(value.find("use_regex"))
}

/// `IsSequenceId`: a template piece `{"Sequence": {"id": want, ...}}`.
fn is_sequence_id(entry: &Value, want: &str) -> bool {
    entry.is_object()
        && entry.len() == 1
        && entry
            .find("Sequence")
            .is_some_and(|sequence| sequence.is_object() && sequence.member_str("id", "") == want)
}

/// `IsEosSpecial`: a template piece `{"SpecialToken": {"id":
/// "<|endoftext|>", ...}}`.
fn is_eos_special(entry: &Value) -> bool {
    entry.is_object()
        && entry.len() == 1
        && entry.find("SpecialToken").is_some_and(|special| {
            special.is_object() && special.member_str("id", "") == control_tokens::END_OF_TEXT
        })
}

/// `IsInertTemplateProcessing`. Qwen3-Embedding's tokenizer.json wraps the
/// byte-level stages in a Sequence: the post-processor is [ByteLevel,
/// TemplateProcessing], and a decoder may be a one-stage Sequence. The
/// engine never applies the template, so only one that appends nothing but
/// `<|endoftext|>` (single [A, `<|endoftext|>`], pair [A, B,
/// `<|endoftext|>`]) can be ignored; the caller appends that token itself
/// where the model needs it (Gufo #1777).
fn is_inert_template_processing(value: &Value) -> bool {
    if !has_type(value, "TemplateProcessing") {
        return false;
    }
    let (Some(single), Some(pair)) = (value.find("single"), value.find("pair")) else {
        return false;
    };
    if !single.is_array() || single.len() != 2 || !pair.is_array() || pair.len() != 3 {
        return false;
    }
    let (single, pair) = (single.items(), pair.items());
    is_sequence_id(&single[0], "A")
        && is_eos_special(&single[1])
        && is_sequence_id(&pair[0], "A")
        && is_sequence_id(&pair[1], "B")
        && is_eos_special(&pair[2])
}

/// `IsByteLevelDecoder`: a plain ByteLevel decoder, or a Sequence of exactly
/// that one stage. Two ByteLevel decoders would unescape twice.
fn is_byte_level_decoder(value: &Value) -> bool {
    if is_plain_byte_level(value) {
        return true;
    }
    has_type(value, "Sequence")
        && value.find("decoders").is_some_and(|stages| {
            stages.is_array() && stages.len() == 1 && is_plain_byte_level(&stages.items()[0])
        })
}

/// `IsByteLevelPostProcessor`: a plain ByteLevel post-processor, or a
/// Sequence of one plain ByteLevel and at most one inert
/// TemplateProcessing, in either order.
fn is_byte_level_post_processor(value: &Value) -> bool {
    if is_plain_byte_level(value) {
        return true;
    }
    let Some(stages) = value.find("processors").filter(|_| has_type(value, "Sequence")) else {
        return false;
    };
    if !stages.is_array() {
        return false;
    }
    let (mut byte_level, mut templates) = (0, 0);
    for stage in stages.items() {
        if is_plain_byte_level(stage) {
            byte_level += 1;
        } else if is_inert_template_processing(stage) {
            templates += 1;
        } else {
            return false;
        }
    }
    byte_level == 1 && templates <= 1
}

/// The pre-tokenizer of a tokenizer.json pipeline this tokenizer encodes
/// exactly as the reference does (`UnsupportedTokenizerJsonPipeline`): NFC
/// with the Qwen3.5 or the Qwen3 split, or Qwen4's pipeline (no
/// normalization, the Qwen3.5 split, `ignore_merges`). Any other pipeline
/// would encode differently. `model` is the file's BPE object.
fn tokenizer_json_pipeline(root: &Value, model: &Value) -> Result<PreTokenizer, String> {
    let normalizer = root.find("normalizer");
    let ignore_merges = model.find("ignore_merges");
    let qwen4 = normalizer.is_none_or(Value::is_null)
        && ignore_merges.is_some_and(|value| value.is_bool() && value.as_bool(false));
    if !qwen4 && normalizer.is_none_or(|value| !has_type(value, "NFC") || value.len() != 1) {
        return Err("tokenizer.json normalizer is not NFC".into());
    }
    let stages = root
        .find("pre_tokenizer")
        .filter(|pre| has_type(pre, "Sequence"))
        .and_then(|pre| pre.find("pretokenizers"))
        .filter(|stages| stages.is_array() && stages.len() == 2)
        .ok_or("tokenizer.json pre-tokenizer is not the Qwen3.5 split and byte level")?
        .items();
    let split = &stages[0];
    let regex = Some(split)
        .filter(|split| has_type(split, "Split"))
        .and_then(|split| split.find("pattern"))
        .and_then(|pattern| pattern.find("Regex"))
        .filter(|regex| {
            regex.is_string()
                && (regex.str() == QWEN35_SPLIT_REGEX || regex.str() == QWEN3_SPLIT_REGEX)
                && split.member_str("behavior", "") == "Isolated"
                && is_false(split.find("invert"))
        })
        .ok_or("tokenizer.json split is not the Qwen3.5 or Qwen3 pattern")?;
    let qwen3_split = regex.str() == QWEN3_SPLIT_REGEX;
    if qwen4 && qwen3_split {
        return Err("tokenizer.json split is not the Qwen3.5 pattern".into());
    }
    if !is_plain_byte_level(&stages[1]) {
        return Err("tokenizer.json pre-tokenizer does not end in plain byte level".into());
    }
    if !is_null_or(root.find("decoder"), is_byte_level_decoder)
        || !is_null_or(root.find("post_processor"), is_byte_level_post_processor)
    {
        return Err("tokenizer.json decoder or post-processor is not byte level".into());
    }
    let empty_string = |value: &Value| value.is_string() && value.str().is_empty();
    if !is_null_or(model.find("dropout"), |_| false)
        || !is_null_or(model.find("unk_token"), |_| false)
        || !is_null_or(model.find("continuing_subword_prefix"), empty_string)
        || !is_null_or(model.find("end_of_word_suffix"), empty_string)
        || !is_false(model.find("byte_fallback"))
        || (!qwen4 && !is_false(ignore_merges))
    {
        return Err("tokenizer.json BPE options are not the defaults".into());
    }
    Ok(if qwen4 {
        PreTokenizer::Qwen4
    } else if qwen3_split {
        PreTokenizer::Qwen2
    } else {
        PreTokenizer::Qwen35
    })
}

/// The tokens that end generation (`QwenTokenizer::IsStopToken`): the EOS
/// and the vocabulary's `<|endoftext|>`, whichever exist.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StopTokens {
    eos: Option<TokenId>,
    endoftext: Option<TokenId>,
}

impl StopTokens {
    pub fn contains(self, token: TokenId) -> bool {
        Some(token) == self.eos || Some(token) == self.endoftext
    }
}

#[derive(Clone)]
pub struct QwenTokenizer {
    bpe: BpeTokenizer,
    special: Vec<(Vec<u8>, TokenId)>,
    pub eos: Option<TokenId>,
    pub bos: Option<TokenId>,
    pub pad: Option<TokenId>,
    endoftext: Option<TokenId>,
}

impl QwenTokenizer {
    pub fn from_gguf(gguf: &Gguf<'_>) -> Result<Self, String> {
        let tokens = gguf
            .strings("tokenizer.ggml.tokens")
            .filter(|t| !t.is_empty())
            .ok_or("GGUF metadata lacks tokenizer.ggml.tokens")?;
        let merges = gguf.strings("tokenizer.ggml.merges").unwrap_or_default();
        let special: Vec<(Vec<u8>, TokenId)> = tokens
            .iter()
            .enumerate()
            .filter(|(_, t)| is_special(t))
            .map(|(id, t)| (t.to_vec(), id as TokenId))
            .collect();
        let find =
            |name: &str| special.iter().find(|(t, _)| t == name.as_bytes()).map(|&(_, id)| id);
        let mut bpe = BpeTokenizer::new(tokens, merges, &special)?;
        // Qwen4 keeps the Qwen3.5 vocabulary and split, but its reference
        // encoder (tiktoken) normalises nothing and takes a piece that is a
        // vocabulary entry whole. llama.cpp names the Qwen3 split (letters
        // only, no marks) "qwen2" in GGUF metadata; the Qwen3.5 split
        // (letters and marks) is "qwen35". Both Qwen3 labels take the Qwen3
        // split, matching their tokenizer.json (Gufo #1970).
        match gguf.string("tokenizer.ggml.pre") {
            Some(b"qwen35") => bpe = bpe.with_pre_tokenizer(PreTokenizer::Qwen35),
            Some(b"qwen4") => bpe = bpe.with_pre_tokenizer(PreTokenizer::Qwen4),
            Some(b"qwen2" | b"qwen3") => bpe = bpe.with_pre_tokenizer(PreTokenizer::Qwen2),
            _ => {}
        }
        // The vocabulary names the stop tokens; fixed IDs of one Qwen
        // generation are ordinary tokens in another.
        let endoftext = find("<|endoftext|>");
        let eos =
            gguf.u32("tokenizer.ggml.eos_token_id").or_else(|| find("<|im_end|>")).or(endoftext);
        let bos = gguf.u32("tokenizer.ggml.bos_token_id").or_else(|| find("<|im_start|>"));
        let pad = gguf.u32("tokenizer.ggml.padding_token_id").or(endoftext);
        Ok(Self { bpe, special, eos, bos, pad, endoftext })
    }

    /// The tokenizer of a Hugging Face `tokenizer.json`, its table padded to
    /// `vocab_size` IDs (when nonzero) as GGUF conversions do
    /// (`CreateFromTokenizerJson`). Special tokens, pre-tokenizer and
    /// BOS/EOS/padding match [`Self::from_gguf`] on the GGUF conversion of
    /// the same tokenizer. Only the Qwen3.5 pipeline (NFC, its split,
    /// byte-level BPE with default options), the Qwen3 one (the same with
    /// Qwen3's split) and the Qwen4 one (no normalizer, the Qwen3.5 split,
    /// `ignore_merges`) are accepted; any other file, or IDs at or past
    /// `vocab_size`, fails.
    pub fn from_tokenizer_json(text: &str, vocab_size: usize) -> Result<Self, String> {
        let root =
            json::parse_str(text).map_err(|error| format!("invalid tokenizer.json: {error}"))?;
        let model = root
            .find("model")
            .filter(|model| model.member_str("type", "") == "BPE")
            .ok_or("tokenizer.json is not a BPE tokenizer")?;
        let (Some(vocab), Some(merge_list)) = (
            model.find("vocab").filter(|vocab| vocab.is_object()),
            model.find("merges").filter(|merges| merges.is_array()),
        ) else {
            return Err("tokenizer.json misses its vocabulary or merges".into());
        };
        let added = match root.find("added_tokens") {
            Some(added) if !added.is_array() => {
                return Err("tokenizer.json added_tokens is not an array".into());
            }
            added => added.map(Value::items).unwrap_or_default(),
        };
        let pre_tokenizer = tokenizer_json_pipeline(&root, model)?;
        // Every ID addresses an embedding row: below `vocab_size` when it is
        // given, otherwise dense over the entries.
        let id_limit = if vocab_size != 0 { vocab_size } else { vocab.len() + added.len() };
        // GGUF conversions pad unused IDs to the model's vocabulary size with
        // "[PAD<id>]"; the same table keeps IDs and decoding identical.
        let mut tokens: Vec<String> = Vec::new();
        let mut present: Vec<bool> = Vec::new();
        let mut place = |id_value: &Value, token: &str| -> Result<(), String> {
            let id = id_value.as_size(usize::MAX);
            if id >= id_limit || id >= INVALID_TOKEN_ID {
                return Err(format!("tokenizer.json id out of range: {token}"));
            }
            if id >= tokens.len() {
                tokens.resize(id + 1, String::new());
                present.resize(id + 1, false);
            }
            // An added token repeats its vocabulary entry; anything else is
            // a conflict.
            if present[id] && tokens[id] != token {
                return Err(format!(
                    "tokenizer.json assigns id {id} to both {} and {token}",
                    tokens[id]
                ));
            }
            token.clone_into(&mut tokens[id]);
            present[id] = true;
            Ok(())
        };
        for (token, id) in vocab.members() {
            place(id, token)?;
        }
        for entry in added {
            let (Some(id), Some(content)) =
                (entry.find("id"), entry.find("content").filter(|content| content.is_string()))
            else {
                return Err("tokenizer.json has an invalid added token".into());
            };
            // Only control tokens are matched whole before BPE.
            if !is_special(content.str().as_bytes())
                || !is_false(entry.find("lstrip"))
                || !is_false(entry.find("rstrip"))
                || !is_false(entry.find("single_word"))
            {
                return Err(format!(
                    "tokenizer.json has an unsupported added token: {}",
                    content.str()
                ));
            }
            place(id, content.str())?;
        }
        if tokens.len() < vocab_size {
            tokens.resize(vocab_size, String::new());
            present.resize(vocab_size, false);
        }
        for (id, (token, present)) in tokens.iter_mut().zip(&present).enumerate() {
            if !present {
                *token = format!("[PAD{id}]");
            }
        }
        let mut ids: HashMap<&str, TokenId> = HashMap::with_capacity(tokens.len());
        for (id, token) in tokens.iter().enumerate() {
            if ids.insert(token, id as TokenId).is_some() {
                return Err(format!("tokenizer.json repeats the token {token}"));
            }
        }
        // `BpeTokenizer::new` splits each merge at its single space, so
        // neither part may hold one; both parts and their concatenation are
        // entries.
        let mut merges: Vec<String> = Vec::with_capacity(merge_list.len());
        for merge in merge_list.items() {
            let (left, right) = match merge.items() {
                _ if merge.is_string() => merge.str().split_once(' ').ok_or_else(|| {
                    format!("tokenizer.json has an invalid merge: {}", merge.str())
                })?,
                [left, right] if left.is_string() && right.is_string() => (left.str(), right.str()),
                _ => return Err("tokenizer.json has an invalid merge".into()),
            };
            if left.is_empty()
                || right.is_empty()
                || left.contains(' ')
                || right.contains(' ')
                || !ids.contains_key(left)
                || !ids.contains_key(right)
                || !ids.contains_key(format!("{left}{right}").as_str())
            {
                return Err(format!("tokenizer.json has an invalid merge: {left} {right}"));
            }
            merges.push(format!("{left} {right}"));
        }
        // The same scan as `from_gguf` over the same table.
        let special: Vec<(Vec<u8>, TokenId)> = tokens
            .iter()
            .enumerate()
            .filter(|(_, t)| is_special(t.as_bytes()))
            .map(|(id, t)| (t.as_bytes().to_vec(), id as TokenId))
            .collect();
        let find =
            |name: &str| special.iter().find(|(t, _)| t == name.as_bytes()).map(|&(_, id)| id);
        let bpe = BpeTokenizer::new(&tokens, &merges, &special)?.with_pre_tokenizer(pre_tokenizer);
        let endoftext = find("<|endoftext|>");
        let eos = find("<|im_end|>").or(endoftext);
        // As the official GGUF metadata: <|endoftext|> is both BOS and
        // padding.
        let (bos, pad) = match endoftext {
            Some(id) => (Some(id), Some(id)),
            None => (find("<|im_start|>"), None),
        };
        Ok(Self { bpe, special, eos, bos, pad, endoftext })
    }

    pub fn stop_tokens(&self) -> StopTokens {
        StopTokens { eos: self.eos, endoftext: self.endoftext }
    }

    pub fn vocab_size(&self) -> usize {
        self.bpe.vocab_size()
    }

    /// Encodes text; added tokens are recognised anywhere in it.
    pub fn encode(&self, text: &str) -> Vec<TokenId> {
        self.bpe.encode(text)
    }

    /// Encodes text as text: a spelled added token stays its characters.
    pub fn encode_text(&self, text: &str) -> Vec<TokenId> {
        self.bpe.encode_plain(text)
    }

    /// [`Self::encode_text`] over bytes that may hold ill-formed UTF-8, such
    /// as a decoded token range ([`Self::decode`]).
    pub fn encode_text_bytes(&self, bytes: &[u8]) -> Vec<TokenId> {
        self.bpe.encode_plain_bytes(bytes)
    }

    /// Whether `text` spells one of the added tokens [`Self::encode`]
    /// recognises.
    pub fn spells_special_token(&self, text: &str) -> bool {
        // Every added token starts with '<': only those positions are checked.
        let bytes = text.as_bytes();
        memchr::memchr_iter(b'<', bytes)
            .any(|at| self.special.iter().any(|(token, _)| bytes[at..].starts_with(token)))
    }

    /// Each token's bytes and whether it stops generation, for grammar
    /// masks (`BuildConstraintVocabulary` over `DecodeTokenCopy` and
    /// `IsStopToken`).
    pub fn constraint_vocabulary(&self) -> crate::text::Result<ConstraintVocabulary> {
        let size = u32::try_from(self.vocab_size())
            .map_err(|_| crate::text::Error::invalid("vocabulary exceeds the token ID range"))?;
        let stops = self.stop_tokens();
        ConstraintVocabulary::new(size, |id| {
            Ok(Piece { text: self.bpe.decode_token(id), stop: stops.contains(id) })
        })
    }

    /// Raw bytes of `ids`; may end inside a UTF-8 sequence.
    pub fn decode(&self, ids: &[TokenId]) -> Vec<u8> {
        ids.iter().flat_map(|&id| self.bpe.decode_token(id)).collect()
    }

    /// The IDs of the special tokens, in vocabulary order.
    pub fn special_ids(&self) -> impl Iterator<Item = TokenId> + '_ {
        self.special.iter().map(|&(_, id)| id)
    }

    pub fn special(&self, name: &str) -> Option<TokenId> {
        self.special.iter().find(|(t, _)| t == name.as_bytes()).map(|&(_, id)| id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::tests::{image, string_array};

    /// The tokenizer of `tokens` with merge `a b` and `pre`.
    fn with_pre(tokens: &[&str], pre: &str) -> QwenTokenizer {
        let bytes = image(
            &[
                ("tokenizer.ggml.tokens", 9, string_array(tokens)),
                ("tokenizer.ggml.merges", 9, string_array(&["a b"])),
                (
                    "tokenizer.ggml.pre",
                    8,
                    [&(pre.len() as u64).to_le_bytes()[..], pre.as_bytes()].concat(),
                ),
            ],
            &[],
            0,
        );
        QwenTokenizer::from_gguf(&Gguf::parse(&bytes).unwrap()).unwrap()
    }

    /// Qwen4 encodes a piece that is a vocabulary entry as that entry, even
    /// where no merge chain reaches it (tiktoken; tokenizer.json
    /// `ignore_merges`), and normalises nothing (Gufo #1624
    /// `TestQwen4IgnoreMerges`, its GGUF part).
    #[test]
    fn qwen4_takes_whole_vocabulary_pieces() {
        let tokens = ["a", "b", "c", "ab", "abc"];
        let qwen4 = with_pre(&tokens, "qwen4");
        assert_eq!(qwen4.encode("abc"), [4], "Qwen4 takes a whole vocabulary piece");
        assert_eq!(qwen4.encode("abca"), [3, 2, 0], "Qwen4 merges a piece that is not an entry");
        assert_eq!(with_pre(&tokens, "qwen35").encode("abc"), [3, 2], "Qwen3.5 merges every piece");
    }

    /// GGUF pre-tokenizer labels for the Qwen3 split: llama.cpp names the
    /// letters-only split "qwen2", and "qwen3" selects the same one. Both
    /// separate a combining mark from its letter and keep digits and words
    /// apart, while qwen35 keeps marks with letters and an unknown or
    /// missing label keeps no split (`TestGgufPreTokenizerQwen2MapsToQwen3`,
    /// Gufo #1970).
    #[test]
    fn gguf_qwen2_and_qwen3_labels_take_the_qwen3_split() {
        let tokens = [
            "a",
            "b",
            "h",
            "i",
            "Ġ",
            "Í",
            "¡",
            "hi",
            "Ġhi",
            "aÍ",
            "aÍ¡",
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "1",
            "11",
            "[PAD18]",
            "[PAD19]",
        ];
        let from_gguf = |pre: Option<&str>| {
            let mut entries = vec![
                ("tokenizer.ggml.model", 8, [&4u64.to_le_bytes()[..], b"gpt2"].concat()),
                ("tokenizer.ggml.tokens", 9, string_array(&tokens)),
                ("tokenizer.ggml.merges", 9, string_array(&["h i", "Ġ hi", "a Í", "aÍ ¡", "1 1"])),
            ];
            if let Some(pre) = pre {
                let value = [&(pre.len() as u64).to_le_bytes()[..], pre.as_bytes()].concat();
                entries.push(("tokenizer.ggml.pre", 8, value));
            }
            QwenTokenizer::from_gguf(&Gguf::parse(&image(&entries, &[], 0)).unwrap()).unwrap()
        };
        for pre in ["qwen2", "qwen3"] {
            let tokenizer = from_gguf(Some(pre));
            assert_eq!(tokenizer.encode("a\u{361}"), [0, 5, 6], "a mark leaves its letter: {pre}");
            assert_eq!(tokenizer.encode("11"), [16, 16], "digits stay apart: {pre}");
            assert_eq!(tokenizer.encode("hi hi"), [7, 8], "words stay apart: {pre}");
        }
        let qwen35 = from_gguf(Some("qwen35"));
        assert_eq!(qwen35.encode("a\u{361}"), [10], "qwen35 keeps a mark with its letter");
        assert_eq!(qwen35.encode("11"), [16, 16], "qwen35 keeps digits apart");
        for pre in [None, Some("unknown")] {
            assert_eq!(from_gguf(pre).encode("11"), [17], "{pre:?} keeps no split");
        }
    }

    #[test]
    fn special_tokens_and_ids_come_from_the_metadata() {
        let tokens = ["a", "b", "ab", "<|im_start|>", "<|im_end|>", "<think>", "<odd>", "<||>"];
        let bytes = image(
            &[
                ("tokenizer.ggml.tokens", 9, string_array(&tokens)),
                ("tokenizer.ggml.merges", 9, string_array(&["a b"])),
                ("tokenizer.ggml.pre", 8, [&6u64.to_le_bytes()[..], b"qwen35"].concat()),
                ("tokenizer.ggml.eos_token_id", 4, 4u32.to_le_bytes().to_vec()),
            ],
            &[],
            0,
        );
        let gguf = Gguf::parse(&bytes).unwrap();
        let t = QwenTokenizer::from_gguf(&gguf).unwrap();
        assert_eq!((t.eos, t.bos, t.pad), (Some(4), Some(3), None));
        let stops = t.stop_tokens();
        assert!(stops.contains(4) && !(0..8).any(|id| id != 4 && stops.contains(id)));
        assert_eq!(t.special("<think>"), Some(5));
        assert_eq!(t.special("<odd>"), None);
        assert_eq!(t.special("<||>"), Some(7));
        assert_eq!(t.encode("ab<|im_end|>"), [2, 4]);
        assert_eq!(t.decode(&[2, 5]), b"ab<think>");
    }

    /// `spells_special_token` before memchr.
    fn reference_spells(special: &[(Vec<u8>, TokenId)], text: &str) -> bool {
        let bytes = text.as_bytes();
        bytes.iter().enumerate().any(|(at, &byte)| {
            byte == b'<' && special.iter().any(|(token, _)| bytes[at..].starts_with(token))
        })
    }

    #[test]
    fn spelled_added_tokens_are_found_as_before() {
        use crate::bpe::tests::{SAMPLE_ADDED, sample_texts};
        // `<|...|>` and `</think>` are added tokens here, `<tag>` is not.
        let tokens: Vec<&str> = ["a", "</think>"].into_iter().chain(SAMPLE_ADDED).collect();
        let bytes = image(&[("tokenizer.ggml.tokens", 9, string_array(&tokens))], &[], 0);
        let gguf = Gguf::parse(&bytes).unwrap();
        let t = QwenTokenizer::from_gguf(&gguf).unwrap();
        let edges =
            ["", "<", "<<", "<</think>", "x</think", "</think>", "<|eot|", "a<|eot|>", "<tag>"];
        let texts: Vec<String> =
            sample_texts(120).into_iter().chain(edges.map(String::from)).collect();
        let mut spelled = 0;
        for text in &texts {
            let spells = t.spells_special_token(text);
            assert_eq!(spells, reference_spells(&t.special, text), "{text:?}");
            spelled += usize::from(spells);
        }
        assert!(0 < spelled && spelled < texts.len(), "{spelled}");
    }

    /// The same small byte-level tokenizer as Hugging Face tokenizer.json
    /// and as its GGUF conversion: "Ġ" spells a space, "Í¡" the bytes CD A1
    /// of U+0361 (a combining mark). IDs 18 and 19 are unused and padded to
    /// vocab_size 20. The pipeline is the one the Qwen3.5 and Qwen3.8
    /// tokenizer.json files use (Gufo's `kQwen35TokenizerJson`).
    const QWEN35_TOKENIZER_JSON: &str = r#"{"version":"1.0",
  "added_tokens":[
    {"id":11,"content":"<|endoftext|>","single_word":false,"lstrip":false,
     "rstrip":false,"normalized":false,"special":true},
    {"id":12,"content":"<|im_start|>","special":true},
    {"id":13,"content":"<|im_end|>","special":true},
    {"id":14,"content":"<think>","special":false},
    {"id":15,"content":"</think>","special":false}],
  "normalizer":{"type":"NFC"},
  "pre_tokenizer":{"type":"Sequence","pretokenizers":[
    {"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
     "behavior":"Isolated","invert":false},
    {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,
     "use_regex":false}]},
  "post_processor":{"type":"ByteLevel","add_prefix_space":false,
    "trim_offsets":false,"use_regex":false},
  "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,
    "use_regex":false},
  "model":{"type":"BPE","dropout":null,"unk_token":null,
    "continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,
    "byte_fallback":false,"ignore_merges":false,
    "vocab":{"a":0,"b":1,"h":2,"i":3,"Ġ":4,"Í":5,"¡":6,"hi":7,"Ġhi":8,
      "aÍ":9,"aÍ¡":10,"1":16,"11":17},
    "merges":["h i",["Ġ","hi"],"a Í","aÍ ¡","1 1"]}}"#;
    const TOKENIZER_JSON_VOCAB_SIZE: usize = 20;

    /// `json` with its first `from` replaced by `to`.
    fn replaced(json: &str, from: &str, to: &str) -> String {
        assert!(json.contains(from), "fixture holds {from}");
        json.replacen(from, to, 1)
    }

    /// The fixture with the first `from` replaced by `to`
    /// (`TokenizerJsonWith`).
    fn tokenizer_json_with(from: &str, to: &str) -> String {
        replaced(QWEN35_TOKENIZER_JSON, from, to)
    }

    /// The fixture with the Qwen3 split (Qwen3-Embedding, Qwen3-Reranker)
    /// in place of the Qwen3.5 one.
    fn with_qwen3_split(json: &str) -> String {
        let json = replaced(json, r"[\\p{L}\\p{M}]+", r"\\p{L}+");
        replaced(&json, r"[^\\s\\p{L}\\p{M}\\p{N}]+", r"[^\\s\\p{L}\\p{N}]+")
    }

    fn load_json(json: &str) -> Result<QwenTokenizer, String> {
        QwenTokenizer::from_tokenizer_json(json, TOKENIZER_JSON_VOCAB_SIZE)
    }

    fn gguf_string(text: &str) -> Vec<u8> {
        [&(text.len() as u64).to_le_bytes()[..], text.as_bytes()].concat()
    }

    /// Gufo v0.40.0's `TestTokenizerJsonMatchesGguf`.
    #[test]
    fn tokenizer_json_matches_gguf() {
        let from_json = load_json(QWEN35_TOKENIZER_JSON).unwrap();
        let gguf_tokens = [
            "a",
            "b",
            "h",
            "i",
            "Ġ",
            "Í",
            "¡",
            "hi",
            "Ġhi",
            "aÍ",
            "aÍ¡",
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "1",
            "11",
            "[PAD18]",
            "[PAD19]",
        ];
        let bytes = image(
            &[
                ("tokenizer.ggml.model", 8, gguf_string("gpt2")),
                ("tokenizer.ggml.pre", 8, gguf_string("qwen35")),
                ("tokenizer.ggml.eos_token_id", 4, 13u32.to_le_bytes().to_vec()),
                ("tokenizer.ggml.bos_token_id", 4, 11u32.to_le_bytes().to_vec()),
                ("tokenizer.ggml.padding_token_id", 4, 11u32.to_le_bytes().to_vec()),
                ("tokenizer.ggml.tokens", 9, string_array(&gguf_tokens)),
                ("tokenizer.ggml.merges", 9, string_array(&["h i", "Ġ hi", "a Í", "aÍ ¡", "1 1"])),
            ],
            &[],
            0,
        );
        let from_gguf = QwenTokenizer::from_gguf(&Gguf::parse(&bytes).unwrap()).unwrap();

        assert_eq!(
            (from_json.vocab_size(), from_gguf.vocab_size()),
            (TOKENIZER_JSON_VOCAB_SIZE, TOKENIZER_JSON_VOCAB_SIZE),
            "tokenizer.json pads to the model vocabulary size"
        );
        assert_eq!(
            (from_json.eos, from_json.bos, from_json.pad),
            (Some(13), Some(11), Some(11)),
            "tokenizer.json EOS, BOS and padding match the GGUF metadata"
        );
        assert_eq!(
            (from_json.eos, from_json.bos, from_json.pad),
            (from_gguf.eos, from_gguf.bos, from_gguf.pad),
            "EOS, BOS and padding are identical"
        );
        let specials = |t: &QwenTokenizer| t.special_ids().collect::<Vec<_>>();
        assert_eq!(specials(&from_json), specials(&from_gguf), "the same special tokens");
        for id in 0..TOKENIZER_JSON_VOCAB_SIZE as TokenId {
            assert_eq!(
                (from_json.stop_tokens().contains(id), from_json.decode(&[id])),
                (from_gguf.stop_tokens().contains(id), from_gguf.decode(&[id])),
                "token {id} matches"
            );
        }
        assert!(
            specials(&from_json).contains(&14) && !specials(&from_json).contains(&10),
            "control tokens are special and BPE pieces are not"
        );

        for text in [
            "hi hi",
            "11 1",
            "a\u{0361}b",
            "<|im_start|>hi<think>a\u{0361}</think><|im_end|>",
            "ba\u{0361} hi<|endoftext|>",
        ] {
            let encoded = from_json.encode(text);
            assert_eq!(encoded, from_gguf.encode(text), "tokenizer.json and GGUF encode alike");
            assert_eq!(from_json.decode(&encoded), text.as_bytes(), "tokenizer.json round-trips");
        }
        assert_eq!(from_json.encode("hi hi"), [7, 8], "array and string merges both apply");
        assert_eq!(
            from_json.encode("a\u{0361}"),
            [10],
            "the Qwen3.5 split keeps a combining mark with its letter"
        );
        assert_eq!(from_json.encode("11"), [16, 16], "the Qwen3.5 split keeps digits apart");

        // The Qwen3 split (Qwen3-Embedding, Qwen3-Reranker) loads too. Its
        // words are letters only, so the mark leaves its letter's piece: "a"
        // and the two bytes of U+0361 are separate pieces, and no merge joins
        // them.
        let qwen3 = load_json(&with_qwen3_split(QWEN35_TOKENIZER_JSON)).unwrap();
        assert_eq!(
            qwen3.encode("a\u{0361}"),
            [0, 5, 6],
            "the Qwen3 split separates a combining mark from its letter"
        );
        for text in ["hi hi", "11", "ba hi"] {
            assert_eq!(qwen3.encode(text), from_json.encode(text), "the two splits agree: {text}");
        }
        let error = QwenTokenizer::from_tokenizer_json(
            &tokenizer_json_with(r"\\p{N}|", r"\\p{N}\\p{N}|"),
            TOKENIZER_JSON_VOCAB_SIZE,
        )
        .err()
        .unwrap();
        assert!(error.contains("Qwen3.5 or Qwen3 pattern"), "another split is refused: {error}");

        // Without `vocab_size` the table ends at the last entry.
        let unpadded = QwenTokenizer::from_tokenizer_json(QWEN35_TOKENIZER_JSON, 0).unwrap();
        assert_eq!(unpadded.vocab_size(), 18, "tokenizer.json without vocab_size loads unpadded");
        // An added token may repeat its vocabulary entry.
        load_json(&tokenizer_json_with(
            r#""id":15,"#,
            r#""id":13,"content":"<|im_end|>"},{"id":15,"#,
        ))
        .unwrap();
    }

    /// The tokenizer.json part of Gufo v0.40.0's `TestQwen4IgnoreMerges`:
    /// no normalizer and `ignore_merges` take a piece that is a vocabulary
    /// entry whole.
    #[test]
    fn tokenizer_json_ignore_merges_takes_whole_vocabulary_pieces() {
        let json = tokenizer_json_with(r#""aÍ ¡","#, "");
        let merges_only = load_json(&json).unwrap();
        let json = replaced(&json, r#""normalizer":{"type":"NFC"}"#, r#""normalizer":null"#);
        let json = replaced(&json, r#""ignore_merges":false"#, r#""ignore_merges":true"#);
        let ignore_merges = load_json(&json).unwrap();
        assert_eq!(merges_only.encode("a\u{0361}"), [9, 6]);
        assert_eq!(
            ignore_merges.encode("a\u{0361}"),
            [10],
            "tokenizer.json ignore_merges takes a whole vocabulary piece"
        );
        assert_eq!(
            ignore_merges.encode("ba\u{0361}"),
            [1, 9, 6],
            "tokenizer.json ignore_merges merges a piece that is not an entry"
        );
        let error = load_json(&with_qwen3_split(&json)).err().unwrap();
        assert!(
            error.contains("Qwen3.5 pattern"),
            "ignore_merges with the Qwen3 split is refused: {error}"
        );
    }

    /// Gufo v0.40.0's `TestTokenizerJsonRejectsUnsupported`: every file this
    /// tokenizer cannot encode exactly as the reference fails.
    /// Qwen3-Embedding-0.6B wraps the byte-level post-processor in a
    /// Sequence ([ByteLevel, TemplateProcessing]) while its decoder stays a
    /// direct ByteLevel. Inert Sequence forms load and encode as the direct
    /// ones; stages that would change the output stay refused
    /// (`TestTokenizerJsonSequenceByteLevel`, Gufo #1777).
    #[test]
    fn tokenizer_json_sequence_byte_level() {
        // The fixture with the object after `"key":` replaced.
        let with_object = |key: &str, replacement: &str| {
            let json = QWEN35_TOKENIZER_JSON;
            let at = json.find(&format!("\"{key}\":")).expect("fixture holds the key");
            let open = at + json[at..].find('{').expect("fixture holds an object");
            let mut depth = 0;
            let mut close = None;
            for (i, byte) in json.bytes().enumerate().skip(open) {
                match byte {
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            close = Some(i);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let close = close.expect("fixture object closes");
            format!("{}{replacement}{}", &json[..open], &json[close + 1..])
        };
        let direct = load_json(QWEN35_TOKENIZER_JSON).expect("direct ByteLevel loads");
        const SEQUENCE_POST: &str = r#"{"type":"Sequence","processors":[{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|endoftext|>","type_id":0}}],"pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":0}},{"SpecialToken":{"id":"<|endoftext|>","type_id":0}}],"special_tokens":{"<|endoftext|>":{"id":"<|endoftext|>","ids":[11],"tokens":["<|endoftext|>"]}}}]}"#;
        let wrapped = load_json(&with_object("post_processor", SEQUENCE_POST))
            .expect("Sequence-wrapped ByteLevel post-processor loads");
        assert_eq!(wrapped.encode("hi hi"), direct.encode("hi hi"));
        assert_eq!(wrapped.decode(&[7, 8]), direct.decode(&[7, 8]));
        const SEQUENCE_DECODER: &str = r#"{"type":"Sequence","decoders":[{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]}"#;
        load_json(&with_object("decoder", SEQUENCE_DECODER))
            .expect("Sequence-wrapped ByteLevel decoder loads");
        let rejected = |replacement: &str, key: &str, what: &str| {
            let error = load_json(&with_object(key, replacement))
                .err()
                .unwrap_or_else(|| panic!("tokenizer.json is rejected: {what}"));
            assert!(!error.is_empty(), "tokenizer.json is rejected with a reason: {what}");
        };
        rejected(
            r#"{"type":"Sequence","processors":[{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},{"type":"Metaspace","add_prefix_space":false}]}"#,
            "post_processor",
            "Sequence ByteLevel plus Metaspace",
        );
        rejected(
            r#"{"type":"Sequence","processors":[{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|im_start|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|endoftext|>","type_id":0}}],"pair":[{"SpecialToken":{"id":"<|im_start|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":0}},{"SpecialToken":{"id":"<|endoftext|>","type_id":0}}],"special_tokens":{"<|endoftext|>":{"id":"<|endoftext|>","ids":[11],"tokens":["<|endoftext|>"]}}} ]}"#,
            "post_processor",
            "Sequence ByteLevel plus TemplateProcessing with a leading token",
        );
        rejected(
            r#"{"type":"Sequence","processors":[{"type":"Metaspace","add_prefix_space":false}]}"#,
            "post_processor",
            "Sequence without ByteLevel",
        );
        rejected(
            r#"{"type":"Sequence","processors":[{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":false}]}"#,
            "post_processor",
            "Sequence with a prefix space",
        );
        rejected(
            r#"{"type":"Sequence","decoders":[{"type":"Metaspace"}]}"#,
            "decoder",
            "Sequence decoder without ByteLevel",
        );
        rejected(
            r#"{"type":"Sequence","decoders":[{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]}"#,
            "decoder",
            "Sequence decoder that unescapes twice",
        );
        rejected(r#"{"type":"Sequence","decoders":[]}"#, "decoder", "empty Sequence decoder");
        const EOS_TEMPLATE: &str = r#"{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|endoftext|>","type_id":0}}],"pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":0}},{"SpecialToken":{"id":"<|endoftext|>","type_id":0}}],"special_tokens":{}}"#;
        const BYTE_LEVEL: &str = r#"{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}"#;
        rejected(
            &format!(
                r#"{{"type":"Sequence","processors":[{BYTE_LEVEL},{EOS_TEMPLATE},{EOS_TEMPLATE}]}}"#
            ),
            "post_processor",
            "Sequence post-processor that appends EOS twice",
        );
        rejected(
            &format!(
                r#"{{"type":"Sequence","processors":[{{"type":"Sequence","processors":[{BYTE_LEVEL}]}},{EOS_TEMPLATE}]}}"#
            ),
            "post_processor",
            "nested Sequence post-processor",
        );
    }

    #[test]
    fn tokenizer_json_rejects_unsupported_files() {
        let rejected = |json: &str, what: &str, vocab_size: usize| {
            let error = QwenTokenizer::from_tokenizer_json(json, vocab_size)
                .err()
                .unwrap_or_else(|| panic!("tokenizer.json is rejected: {what}"));
            assert!(!error.is_empty(), "tokenizer.json is rejected with a reason: {what}");
        };
        let size = TOKENIZER_JSON_VOCAB_SIZE;
        let with = tokenizer_json_with;
        rejected("{", "malformed JSON", size);
        rejected(&with(r#""type":"BPE""#, r#""type":"Unigram""#), "non-BPE model", size);
        // Pipeline: the Qwen3 split (no \p{M}), another normalizer or stage.
        rejected(&with(r"[\\p{L}\\p{M}]+", r"\\p{L}+"), "Qwen3 split pattern", size);
        rejected(
            &with(r#""normalizer":{"type":"NFC"}"#, r#""normalizer":null"#),
            "no normalizer",
            size,
        );
        rejected(&with(r#"{"type":"NFC"}"#, r#"{"type":"NFKC"}"#), "NFKC normalizer", size);
        rejected(&with(r#""pre_tokenizer":"#, r#""unused":"#), "no pre-tokenizer", size);
        rejected(&with(r#""Isolated""#, r#""Removed""#), "split behavior", size);
        rejected(
            &with(r#""add_prefix_space":false"#, r#""add_prefix_space":true"#),
            "byte level with a prefix space",
            size,
        );
        rejected(
            &with(r#""decoder":{"type":"ByteLevel""#, r#""decoder":{"type":"Metaspace""#),
            "decoder",
            size,
        );
        // BPE options other than the defaults.
        rejected(&with(r#""dropout":null"#, r#""dropout":0.1"#), "dropout", size);
        rejected(&with(r#""unk_token":null"#, r#""unk_token":"a""#), "unknown token", size);
        rejected(
            &with(r#""continuing_subword_prefix":"""#, r###""continuing_subword_prefix":"##""###),
            "continuing subword prefix",
            size,
        );
        rejected(
            &with(r#""end_of_word_suffix":"""#, r#""end_of_word_suffix":"</w>""#),
            "end of word suffix",
            size,
        );
        rejected(
            &with(r#""byte_fallback":false"#, r#""byte_fallback":true"#),
            "byte fallback",
            size,
        );
        rejected(
            &with(r#""ignore_merges":false"#, r#""ignore_merges":true"#),
            "ignore merges",
            size,
        );
        // IDs: duplicates, conflicts with added tokens, the vocabulary size.
        rejected(&with(r#""b":1,"#, r#""b":0,"#), "two entries with one id", size);
        rejected(
            &with(r#""id":14,"#, r#""id":7,"#),
            "an added token over a vocabulary entry",
            size,
        );
        rejected(&with(r#""b":1,"#, r#""b":1,"a2":"x","#), "a non-numeric id", size);
        rejected(QWEN35_TOKENIZER_JSON, "an id at vocab_size", 17);
        rejected(&with(r#""b":1,"#, r#""b":1,"[PAD18]":19,"#), "an entry spelled as padding", size);
        // Added tokens: only whole control tokens without stripping.
        rejected(
            &with(r#""added_tokens":["#, r#""added_tokens":{},"unused":["#),
            "non-array added_tokens",
            size,
        );
        rejected(
            &with(r#""content":"<think>""#, r#""content":"thought""#),
            "an added token that is not a control token",
            size,
        );
        rejected(
            &with(r#""content":"<think>","#, r#""content":"<think>","lstrip":true,"#),
            "a stripping added token",
            size,
        );
        // Merges: one space between two entries that merge into an entry.
        rejected(&with(r#""h i""#, "7"), "a numeric merge", size);
        rejected(&with(r#"["Ġ","hi"]"#, r#"["Ġ","hi","a"]"#), "a three-part merge", size);
        rejected(&with(r#""h i""#, r#""hi""#), "a merge without a space", size);
        rejected(&with(r#"["Ġ","hi"]"#, r#"["Ġ"," hi"]"#), "a merge part holding a space", size);
        rejected(&with(r#""h i""#, r#""h z""#), "a merge of an unknown token", size);
        rejected(&with(r#""a Í""#, r#""a b""#), "a merge into an unknown token", size);
    }
}
