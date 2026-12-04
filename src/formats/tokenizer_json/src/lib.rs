//! Hugging Face `tokenizer.json` files: Gufo 0.39.0's
//! `src/formats/tokenizer_json`, whose `parser.rs` is taken verbatim, without
//! its C ABI. [`parse`] reads the
//! vocabulary, merges, added tokens, the post-processor's template IDs and
//! the model, normalizer and pre-tokenizer settings each tokenizer checks;
//! the JSON goes through gufo-json's value tree within its byte and value
//! limits.

#![forbid(unsafe_code)]

mod parser;

pub use parser::{AddedToken, MergeEntry, Meta, ParseError, TokenizerJson, VocabEntry, parse};
