//! The tokenizer of the released GGUF: its ids equal the C++ tool's, and the
//! token checks of `tests/text/nemochonk_text_test.cpp --model`.
//!
//! `cargo test -p gufo-nemochonk-nano --features models --test text_model`,
//! with `GUFO_NEMOCHONK_NANO_MODEL` naming the trunk's first shard (only
//! headers are read, through a mapping) and `GUFO_NEMOCHONK_NANO_FIXTURES` the
//! model's reference fixtures, whose `tokenizer` directory holds the texts
//! and the ids `nemochonk_tokenize_tool` printed for them
//! (`tests/reference/build.sh`). Without them the tests fail. No device is
//! needed.

#![cfg(feature = "models")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use common::{check_image_tokens, check_render_tokens, model_path, tokenizer};
use gufo_nemochonk_nano::text::chat_template::control;
use gufo_nemochonk_nano::text::gguf_meta::with_tokenizer_data;
use gufo_nemochonk_nano::text::tokenizer::{StreamDecoder, TokenId};

#[test]
fn vocabulary() {
    let path = model_path("GUFO_NEMOCHONK_NANO_MODEL");
    with_tokenizer_data(&path, |data| {
        assert_eq!((data.model, data.pre), (&b"gpt2"[..], &b"tekken-num3"[..]));
        assert!(!data.chat_template.is_empty());
        Ok(())
    })
    .unwrap();
    let tok = tokenizer();
    assert_eq!(tok.vocab_size(), 262_144);
    assert_eq!(tok.eos_id(), tok.find_special(control::EOS.as_bytes()));
    for spelling in [
        control::BOS,
        control::EOS,
        control::INST,
        control::INST_END,
        control::TOOLS,
        control::TOOLS_END,
        control::RESULTS,
        control::RESULTS_END,
        control::CALLS,
        control::ARGS,
        control::CALL_ID,
        control::SYSTEM,
        control::SYSTEM_END,
        control::THINK,
        control::THINK_END,
        control::SETTINGS,
        control::SETTINGS_END,
        control::IMG,
        control::IMG_BREAK,
        control::IMG_END,
    ] {
        assert!(tok.find_special(spelling.as_bytes()).is_some(), "{spelling}");
    }
}

/// The ids of the C++ tokenizer, with and without control tokens parsed.
#[test]
fn reference_ids() {
    let tok = tokenizer();
    let dir = std::env::var_os("GUFO_NEMOCHONK_NANO_FIXTURES")
        .map(std::path::PathBuf::from)
        .expect("GUFO_NEMOCHONK_NANO_FIXTURES must name the model's reference fixtures")
        .join("tokenizer");
    let (mut texts, mut tokens) = (0, 0);
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|extension| extension != "txt") {
            continue;
        }
        let text = std::fs::read(&path).unwrap();
        for (extension, special) in [("ids", true), ("no-special.ids", false)] {
            let want: Vec<TokenId> = std::fs::read_to_string(path.with_extension(extension))
                .unwrap()
                .lines()
                .map(|id| id.parse().unwrap())
                .collect();
            let got = tok.encode(&text, special);
            let first = std::iter::zip(&got, &want).position(|(got, want)| got != want);
            assert!(got == want, "{} ({extension}): first at {first:?}", path.display());
            assert!(tok.decode(&got) == text, "{} ({extension})", path.display());
            tokens += got.len();
        }
        texts += 1;
    }
    println!("{texts} texts, {tokens} tokens");
    assert!(texts >= 15 && tokens > 20_000, "{texts} texts, {tokens} tokens");
}

/// Streamed text never splits a character.
#[test]
fn streamed_text() {
    let tok = tokenizer();
    let text = "naïve 😀👨‍👩‍👧 𠀀𪚥 ฯลฯ";
    let mut decoder = StreamDecoder::new(tok);
    let mut streamed = String::new();
    for id in tok.encode(text.as_bytes(), false) {
        streamed.push_str(&String::from_utf8(decoder.push(id)).unwrap());
    }
    assert_eq!(streamed, text);
    assert!(decoder.flush().is_empty());
}

#[test]
fn render_goldens_by_token() {
    assert_eq!(check_render_tokens(tokenizer()), 60);
}

#[test]
fn image_tokens() {
    check_image_tokens(tokenizer());
}
