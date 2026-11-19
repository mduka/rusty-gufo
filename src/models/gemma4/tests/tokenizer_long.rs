//! Long texts against the extension's C++ tokenizer on the real vocabulary:
//! `tokenizer_long.json` holds texts of 2-4 KiB (a chat with repeated short
//! and long lines, Markdown docs, multilingual Markdown, and spelled, broken
//! and nested special tokens with invalid UTF-8) and the IDs of Gufo v0.34.0
//! with the gemma4 extension 4de6bc4 (`Tokenizer::Encode`, special tokens
//! parsed, no BOS). Each text is encoded twice: the second pass answers its
//! long lines from the word cache. `GUFO_GEMMA4_MODEL` names the GGUF; only
//! its header is read.

#![cfg(feature = "models")]
#![allow(clippy::unwrap_used)]

mod common;

use gufo_core::gguf::{Gguf, read_header};
use gufo_gemma4::tokenizer::{TokenId, Tokenizer};

fn from_hex(hex: &str) -> Vec<u8> {
    (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

#[test]
fn long_texts_encode_like_the_cpp_tokenizer() {
    let (header, len) = read_header(&common::env_path("GUFO_GEMMA4_MODEL")).unwrap();
    let gguf = Gguf::parse_prefix(&header, len).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    let fixture = common::read_json("tokenizer_long.json");
    let mut checked = 0;
    for entry in fixture.find("entries").unwrap().items() {
        let name = entry.member_str("name", "");
        let text = from_hex(&entry.member_str("text_hex", ""));
        let want: Vec<TokenId> = entry
            .find("ids")
            .unwrap()
            .items()
            .iter()
            .map(|id| id.as_double(-1.0) as TokenId)
            .collect();
        for pass in ["first", "cached"] {
            assert_eq!(
                tokenizer.encode(&text, false, true),
                want,
                "{name}: token ids differ from the C++ tokenizer ({pass} pass)"
            );
        }
        checked += 1;
    }
    assert_eq!(checked, 4, "long tokenizer fixture incomplete");
}
