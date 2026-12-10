//! The prompt tokenizer: a byte-level tokenizer.json written here (NFC,
//! merges, added tokens, the empty prompt's pad, the loader's refusals;
//! invalid UTF-8 cannot reach `encode`, which takes `&str`) and, with the `models` feature, the pinned checkpoint's
//! `FL2VA/tokenizer/tokenizer.json` under `GUFO_H3_MODEL_ROOT` with Gufo's
//! goldens. A port of Gufo v0.40.0's
//! `tests/models/minimax_h3_tokenizer_test.cpp`; its prompt encoder checks
//! (`CheckNoCpuTensorFallback`, `CheckPromptTokenLimit`) belong to the
//! prompt encoder's tests.

use std::path::Path;

use gufo_minimax_h3::tokenizer::{Tokenizer, TokenizerOptions};

const UNPINNED: TokenizerOptions = TokenizerOptions { require_pinned_h3_contract: false };

/// The byte-level symbol of `byte` (GPT-2's bytes-to-unicode table).
fn byte_symbol(byte: u32) -> char {
    let visible = |b: u32| (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || b >= 0xAE;
    if visible(byte) {
        return char::from_u32(byte).expect("a byte is a scalar value");
    }
    let extra = (0..byte).filter(|&candidate| !visible(candidate)).count() as u32;
    char::from_u32(256 + extra).expect("below U+0200")
}

fn json_string(value: &str) -> String {
    let mut output = String::from("\"");
    for c in value.chars() {
        match c {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{8}' => output.push_str("\\b"),
            '\u{c}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            c => output.push(c),
        }
    }
    output.push('"');
    output
}

/// `WriteTinyTokenizer`: the 256 byte symbols, `AA` from the merge `A A` and
/// two added tokens.
fn write_tiny_tokenizer(path: &Path, normalizer: &str, lstrip: bool) {
    let mut output = format!(
        "{{\"normalizer\":{{\"type\":{}}},\"model\":{{\"type\":\"BPE\",\"unk_token\":null,\"vocab\":{{",
        json_string(normalizer)
    );
    for byte in 0..256u32 {
        if byte != 0 {
            output.push(',');
        }
        output.push_str(&format!("{}:{byte}", json_string(&byte_symbol(byte).to_string())));
    }
    output.push_str(&format!(
        ",\"AA\":500}},\"merges\":[\"A A\"]}},\"added_tokens\":[\
         {{\"id\":151643,\"content\":\"<|endoftext|>\",\"single_word\":false,\"lstrip\":{lstrip},\
         \"rstrip\":false,\"normalized\":false,\"special\":true}},\
         {{\"id\":151644,\"content\":\"<|im_start|>\",\"single_word\":false,\"lstrip\":false,\
         \"rstrip\":false,\"normalized\":false,\"special\":true}}]}}"
    ));
    std::fs::write(path, output).expect("the tokenizer file is written");
}

/// `CheckIds`: `text` encodes to `expected` and decodes back to itself.
fn check_ids(tokenizer: &Tokenizer, text: &str, expected: &[u32]) {
    let ids = tokenizer
        .encode(text, true)
        .unwrap_or_else(|error| panic!("{text:?}: {}", error.message()));
    assert_eq!(ids, expected, "{text:?}");
    let decoded =
        tokenizer.decode(&ids).unwrap_or_else(|error| panic!("{text:?}: {}", error.message()));
    assert_eq!(decoded, text);
}

/// 2,048 times `e` and a combining acute: 6,144 bytes, 4,096 tokens after
/// NFC and BPE.
fn decomposed_prompt() -> String {
    "e\u{301}".repeat(2048)
}

#[test]
fn synthetic_tokenizer() {
    let directory = tempfile::Builder::new().prefix("gufo-h3-tokenizer-test").tempdir().unwrap();
    let valid = directory.path().join("tokenizer-valid.json");
    write_tiny_tokenizer(&valid, "NFC", false);
    let tokenizer =
        Tokenizer::load(&valid, &UNPINNED).unwrap_or_else(|error| panic!("{}", error.message()));
    check_ids(&tokenizer, "AA", &[500]);
    check_ids(&tokenizer, " A", &[32, 65]);
    check_ids(&tokenizer, "\u{e9}", &[195, 169]);
    assert_eq!(tokenizer.encode("e\u{301}", true).unwrap(), [195, 169], "NFC before BPE");
    check_ids(&tokenizer, "<|im_start|>", &[151_644]);
    assert_eq!(tokenizer.added_token_id("<|im_start|>"), Some(151_644));
    assert_eq!(tokenizer.added_token_id("<|endoftext|>"), Some(151_643));
    assert_eq!(tokenizer.added_token_id("<|im_end|>"), None);

    assert!(tokenizer.encode("", false).unwrap().is_empty());
    assert_eq!(tokenizer.encode_prompt("").unwrap(), [Tokenizer::PAD_TOKEN_ID]);

    // The C++ test's invalid UTF-8 ("\xF0\x28\x8C\x28") cannot be a Rust
    // string; `encode` takes `&str`, so it is valid by construction.

    // A byte bound would reject both valid prompts. BPE and NFC determine
    // the sequence length the encoder actually receives.
    let ids = tokenizer.encode_prompt(&"A".repeat(8192)).unwrap();
    assert_eq!(ids.len(), 4096);
    assert!(ids.iter().all(|&id| id == 500));
    let unicode = decomposed_prompt();
    assert_eq!(unicode.len(), 6144);
    assert_eq!(tokenizer.encode_prompt(&unicode).unwrap().len(), 4096);

    let wrong_normalizer = directory.path().join("tokenizer-nfd.json");
    write_tiny_tokenizer(&wrong_normalizer, "NFD", false);
    assert!(Tokenizer::load(&wrong_normalizer, &UNPINNED).is_err(), "NFD refused");

    let unsupported_added = directory.path().join("tokenizer-lstrip.json");
    write_tiny_tokenizer(&unsupported_added, "NFC", true);
    assert!(Tokenizer::load(&unsupported_added, &UNPINNED).is_err(), "lstrip refused");
    let error = Tokenizer::load(&valid, &TokenizerOptions::default())
        .expect_err("the tiny tokenizer is not the pinned H3 tokenizer");
    assert!(
        error.message().starts_with("MiniMax H3 tokenizer load failed: "),
        "{}",
        error.message()
    );
}

#[cfg(feature = "models")]
#[test]
fn pinned_checkpoint() {
    let root = std::env::var_os("GUFO_H3_MODEL_ROOT")
        .filter(|root| !root.is_empty())
        .expect("GUFO_H3_MODEL_ROOT must name the MiniMax-H3 snapshot (with FL2VA/tokenizer/tokenizer.json)");
    let path = Path::new(&root).join("FL2VA/tokenizer/tokenizer.json");
    let tokenizer = Tokenizer::load(&path, &TokenizerOptions::default())
        .unwrap_or_else(|error| panic!("{}: {}", path.display(), error.message()));
    assert_eq!(tokenizer.vocabulary_size(), Tokenizer::TOKENIZER_VOCABULARY_SIZE as usize);
    check_ids(&tokenizer, "A red fox walking through snow", &[32, 2518, 38835, 11435, 1526, 11794]);
    check_ids(
        &tokenizer,
        "Hello, WORLD!  2026\n中文 café's",
        &[9707, 11, 50891, 0, 220, 220, 17, 15, 17, 21, 198, 104_811, 51950, 594],
    );
    check_ids(&tokenizer, "🙂a!\n", &[145_080, 64, 4894]);
    check_ids(&tokenizer, "<|im_start|>", &[151_644]);
    check_ids(
        &tokenizer,
        "A cinematic close-up of a clockwork bird taking flight.",
        &[32, 64665, 3265, 5239, 315, 264, 8866, 1778, 11958, 4633, 10971, 13],
    );
    for prompt in ["A".repeat(8192), decomposed_prompt()] {
        let ids = tokenizer.encode_prompt(&prompt).unwrap();
        assert!(!ids.is_empty() && ids.len() <= 4096);
        println!("Pinned H3 tokenizer: bytes={} tokens={}", prompt.len(), ids.len());
    }
}
