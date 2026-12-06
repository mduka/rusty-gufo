//! The Qwen3.8 tokenizer against the C++ `QwenTokenizer` on a multilingual
//! corpus and on texts of over 1 KiB, and Qwen4's against its reference
//! encoder:
//! cargo test -p gufo-core --features models --test qwen_tokenizer
//!
//! Needs the Qwen3.8 27B GGUF (`GUFO_QWEN27B_MODEL`) and the first file of
//! the Qwen4 35B-A3B GGUF (`GUFO_QWEN4_GGUF`), else the pinned files in the
//! Hugging Face cache, and fails without them.

#![cfg(feature = "models")]
#![allow(clippy::unwrap_used)]

use std::io::Read;
use std::path::PathBuf;

use gufo_core::gguf::Gguf;
use gufo_core::qwen_tokenizer::QwenTokenizer;

/// `variable`, else `cached` in the Hugging Face cache.
fn model(variable: &str, cached: &str) -> PathBuf {
    std::env::var_os(variable).map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(std::env::var_os("HOME").unwrap()).join(".cache/huggingface/hub").join(cached)
    })
}

/// The Qwen3.8 27B tokenizer.
fn tokenizer() -> QwenTokenizer {
    tokenizer_of(&model(
        "GUFO_QWEN27B_MODEL",
        "models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/\
         Qwen3.8-27B-UD-Q4_K_XL.gguf",
    ))
}

/// The model's metadata, which holds the tokenizer, without mapping the
/// file (gufo-core cannot): its first 64 MiB as a tensorless GGUF.
fn tokenizer_of(model: &std::path::Path) -> QwenTokenizer {
    let mut bytes = Vec::new();
    std::fs::File::open(model).unwrap().take(64 << 20).read_to_end(&mut bytes).unwrap();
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
        assert_eq!(unicode_nfc(&decoded), unicode_nfc(text), "text {index} round trip");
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
        let want: Vec<u32> =
            entry["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        assert_eq!(tokenizer.encode(text), want, "{name}");
    }
}

/// Qwen4's vocabulary pieces against its reference encoder (Gufo's
/// `TestQwen4VocabularyPieces`): a piece the vocabulary holds whole is one
/// token, whatever its merges would make of it.
#[test]
fn qwen4_vocabulary_pieces_match_the_reference_encoder() {
    let tokenizer = tokenizer_of(&model(
        "GUFO_QWEN4_GGUF",
        "models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/\
         UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    ));
    let cases: [(&str, &[u32]); 8] = [
        ("\u{52a0}\u{62ff}\u{5927}", &[108_918]),
        ("\u{65b0}\u{52a0}\u{5761}", &[109_160]),
        ("\u{4ff1}\u{4e50}\u{90e8}", &[104_328]),
        (" \u{434}\u{43e}\u{43a}\u{443}\u{43c}\u{435}\u{43d}\u{442}\u{430}", &[159_782]),
        (" \u{628}\u{633}\u{628}\u{628}", &[172_760]),
        (" terdapat", &[172_420]),
        (" \u{e7}e\u{15f}it", &[164_333]),
        // A space joins the following word's piece, which then merges.
        (
            "\u{4ff1}\u{4e50}\u{90e8} \u{65b0}\u{52a0}\u{5761} \u{52a0}\u{62ff}\u{5927} \
             \u{963f}\u{62c9}\u{4f2f}",
            &[
                104_328, 220, 95_882, 95_984, 98_091, 220, 95_984, 97_048, 95_779, 220, 96_970,
                96_406, 98_213,
            ],
        ),
    ];
    for (text, ids) in cases {
        assert_eq!(tokenizer.encode(text), ids, "{text}");
    }
}

fn unicode_nfc(text: &str) -> String {
    use unicode_normalization::UnicodeNormalization;
    text.nfc().collect()
}
