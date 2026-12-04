//! The Qwen3-VL tokenizer of `processor/tokenizer.json` (`tokenizer.cpp`):
//! the vocabulary, merges and added tokens it declares, read by
//! gufo-tokenizer-json as Gufo 0.38.1 reads them, with the settings the C++
//! loader accepts. Text between added tokens is normalised to NFC and split
//! by the Qwen2 regex before byte-level BPE, which the core tokenizer's
//! `qwen2` pre-tokenizer reproduces (the C++ code runs the regex through
//! ICU).

use std::io::Read;
use std::path::Path;

use gufo_core::bpe::{BpeTokenizer, PreTokenizer, TokenId};
use gufo_core::text::{Error, Result};
use gufo_tokenizer_json::ParseError;

/// Vocabulary entries the C++ loader reserves before trimming.
const VOCABULARY: usize = 151_669;
/// Token IDs must stay below the text encoder's vocabulary.
const VOCAB_SIZE: u32 = 151_936;
/// `kMaximumTokenizerBytes`.
const MAX_TOKENIZER_BYTES: u64 = 512 << 20;
/// The Qwen2 split regex the C++ tokenizer accepts.
const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    bpe: BpeTokenizer,
}

/// `ReadTokenizerFile`: the whole file, at most 512 MiB.
fn read_tokenizer_file(path: &Path) -> Result<Vec<u8>> {
    let mut file = std::fs::File::open(path)
        .map_err(|_| Error::runtime(format!("cannot open {}", path.display())))?;
    let size = file
        .metadata()
        .map(|m| m.len())
        .ok()
        .filter(|&size| size <= MAX_TOKENIZER_BYTES)
        .ok_or_else(|| Error::runtime(format!("cannot stat {}", path.display())))?;
    let mut contents = Vec::with_capacity(size as usize);
    file.by_ref()
        .take(size)
        .read_to_end(&mut contents)
        .ok()
        .filter(|&read| read as u64 == size)
        .ok_or_else(|| Error::runtime(format!("cannot read {}", path.display())))?;
    Ok(contents)
}

/// `require_false`: the setting must be present and false.
fn require_false(present: bool, value: bool, key: &str) -> Result<()> {
    if !present || value {
        return Err(Error::runtime(format!(
            "unsupported tokenizer setting: {key}"
        )));
    }
    Ok(())
}

impl Tokenizer {
    /// `Tokenizer::Tokenizer`.
    pub fn load(root: &Path) -> Result<Self> {
        let contents = read_tokenizer_file(&root.join("processor/tokenizer.json"))?;
        let parsed = gufo_tokenizer_json::parse(&contents, VOCAB_SIZE).map_err(|error| {
            let (ParseError::Invalid(message) | ParseError::Internal(message)) = error;
            Error::runtime(if message.is_empty() {
                "invalid Qwen-Image tokenizer".to_string()
            } else {
                message
            })
        })?;
        let meta = &parsed.meta;
        if !meta.has_vocab
            || !meta.has_merges
            || !meta.has_added_tokens
            || meta.pre_tokenizer_sub_count != 2
        {
            return Err(Error::runtime("invalid Qwen-Image tokenizer"));
        }
        if meta.split_type != "Split" || meta.byte_level_type != "ByteLevel" {
            return Err(Error::runtime("unsupported Qwen-Image pre-tokenizer"));
        }
        if meta.model_type != "BPE"
            || meta.split_behavior != "Isolated"
            || !meta.has_dropout
            || !meta.dropout_is_null
            || !meta.continuing_subword_prefix.is_empty()
            || !meta.end_of_word_suffix.is_empty()
        {
            return Err(Error::runtime("unsupported Qwen-Image BPE configuration"));
        }
        require_false(meta.has_split_invert, meta.split_invert, "invert")?;
        require_false(
            meta.has_add_prefix_space,
            meta.add_prefix_space,
            "add_prefix_space",
        )?;
        require_false(meta.has_use_regex, meta.use_regex, "use_regex")?;
        require_false(meta.has_byte_fallback, meta.byte_fallback, "byte_fallback")?;
        require_false(meta.has_ignore_merges, meta.ignore_merges, "ignore_merges")?;
        if meta.split_regex.is_empty() {
            return Err(Error::runtime("missing tokenizer regex"));
        }
        // The C++ tokenizer compiles whatever regex the file names; the
        // pre-tokenizer here is the Qwen2 one.
        if meta.split_regex != PATTERN {
            return Err(Error::runtime("unsupported Qwen-Image pre-tokenizer"));
        }
        if !meta.has_normalizer || meta.normalizer_type != "NFC" {
            return Err(Error::runtime(
                "unsupported Qwen-Image tokenizer normalizer",
            ));
        }
        let mut tokens: Vec<Vec<u8>> = vec![Vec::new(); VOCABULARY];
        let mut install = |id: usize, word: &str| -> Result<()> {
            if id >= VOCAB_SIZE as usize || word.is_empty() {
                return Err(Error::runtime("invalid tokenizer entry"));
            }
            if id >= tokens.len() {
                tokens.resize(id + 1, Vec::new());
            }
            if !tokens[id].is_empty() && tokens[id] != word.as_bytes() {
                return Err(Error::runtime("duplicate tokenizer entry"));
            }
            tokens[id] = word.as_bytes().to_vec();
            Ok(())
        };
        for entry in &parsed.vocab {
            install(entry.id as usize, &entry.token)?;
        }
        let mut specials: Vec<(Vec<u8>, TokenId)> = Vec::new();
        for entry in &parsed.added_tokens {
            let flags = entry.flags_valid;
            require_false(
                entry.has_single_word && flags,
                entry.single_word,
                "single_word",
            )?;
            require_false(entry.has_lstrip && flags, entry.lstrip, "lstrip")?;
            require_false(entry.has_rstrip && flags, entry.rstrip, "rstrip")?;
            require_false(
                entry.has_normalized && flags,
                entry.normalized,
                "normalized",
            )?;
            install(entry.id as usize, &entry.content)?;
            // `emplace` into a map in C++: the first entry of a name wins.
            if !specials
                .iter()
                .any(|(name, _)| name == entry.content.as_bytes())
            {
                specials.push((entry.content.as_bytes().to_vec(), entry.id));
            }
        }
        while tokens.last().is_some_and(Vec::is_empty) {
            tokens.pop();
        }
        let pairs: Vec<Vec<u8>> = parsed
            .merges
            .iter()
            .map(|merge| format!("{} {}", merge.left, merge.right).into_bytes())
            .collect();
        let bpe = BpeTokenizer::new(&tokens, &pairs, &specials)
            .map_err(Error::runtime)?
            .with_pre_tokenizer(PreTokenizer::Qwen2);
        Ok(Self { bpe })
    }

    /// `Tokenizer::Encode`: added tokens anywhere in the text, the earliest
    /// first and the longest on a tie.
    pub fn encode(&self, text: &str) -> Vec<TokenId> {
        self.bpe.encode(text)
    }
}
