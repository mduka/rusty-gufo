//! The Qwen3.8 tokenizer against the C++ `QwenTokenizer` on a multilingual
//! corpus and on texts of over 1 KiB:
//! cargo test -p gufo-core --features models --test qwen_tokenizer
//!
//! Needs the Qwen3.8 27B GGUF (`GUFO_QWEN27B_MODEL`, else the pinned file in
//! the Hugging Face cache) and fails without it.

#![cfg(feature = "models")]
#![allow(clippy::unwrap_used)]

use std::io::Read;
use std::path::PathBuf;

use gufo_core::gguf::Gguf;
use gufo_core::qwen_tokenizer::QwenTokenizer;

fn model() -> PathBuf {
    std::env::var_os("GUFO_QWEN27B_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").unwrap()).join(
                ".cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/\
                 ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-Q4_K_XL.gguf",
            )
        })
}

/// The model's metadata, which holds the tokenizer, without mapping the
/// file (gufo-core cannot): its first 64 MiB as a tensorless GGUF.
fn tokenizer() -> QwenTokenizer {
    let mut bytes = Vec::new();
    std::fs::File::open(model())
        .unwrap()
        .take(64 << 20)
        .read_to_end(&mut bytes)
        .unwrap();
    // The tensor count follows the magic and the version.
    bytes[8..16].fill(0);
    let gguf = Gguf::parse(&bytes).unwrap();
    QwenTokenizer::from_gguf(&gguf).unwrap()
}

#[test]
fn corpus_encodes_like_the_cpp_tokenizer() {
    let texts: Vec<String> =
        serde_json::from_str(include_str!("fixtures/tokenizer_corpus.json")).unwrap();
    let expected: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/qwen3.8-tokenizer.json")).unwrap();
    let tokenizer = tokenizer();
    assert_eq!(tokenizer.vocab_size(), 248_320);
    assert_eq!(tokenizer.eos, Some(248_046));
    // `<|endoftext|>` and `<|im_end|>`; 151643 is an ordinary token here.
    let stops = tokenizer.stop_tokens();
    assert!(stops.contains(248_044) && stops.contains(248_046) && !stops.contains(151_643));
    for (index, text) in texts.iter().enumerate() {
        let want: Vec<u32> = expected["ids"][index]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let ids = tokenizer.encode(text);
        assert_eq!(ids, want, "text {index}: {text:?}");
        // Special tokens decode verbatim, so every text round-trips after NFC.
        let decoded = String::from_utf8(tokenizer.decode(&ids)).unwrap();
        assert_eq!(
            unicode_nfc(&decoded),
            unicode_nfc(text),
            "text {index} round trip"
        );
    }
}

/// Texts of at least 1 KiB, where the piece memo runs: chat prompts of the
/// functional suites, multilingual Markdown, and a span outside NFC with
/// spelled and broken added tokens.
#[test]
fn long_texts_encode_like_the_cpp_tokenizer() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/qwen3.8-tokenizer-long.json")).unwrap();
    let tokenizer = tokenizer();
    let texts = fixture["texts"].as_array().unwrap();
    assert_eq!(texts.len(), 4);
    for entry in texts {
        let name = entry["name"].as_str().unwrap();
        let text = entry["text"].as_str().unwrap();
        assert!(text.len() >= 1024, "{name}");
        let want: Vec<u32> = entry["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(tokenizer.encode(text), want, "{name}");
    }
}

fn unicode_nfc(text: &str) -> String {
    use unicode_normalization::UnicodeNormalization;
    text.nfc().collect()
}
