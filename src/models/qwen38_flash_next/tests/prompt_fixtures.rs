//! Records the prompts of the C++ dumps the forward and session tests read
//! (`tests/reference/cpp_*.cpp`): `prompt<n>.bin` holds the first `n` token
//! IDs (u32, little-endian) of a text, tokenized as text by the trunk's own
//! tokenizer, for n = 12, 50 and 2,600. The text is
//! `docs/development/DESIGN.md` unless `GUFO_FLASH_NEXT_PROMPT_TEXT` names
//! another file; the prompts go to `GUFO_FLASH_NEXT_FIXTURES` (default
//! `target/flash-next`). Record them before the dumps, and the dumps again
//! whenever the prompts change. Headers only, no device:
//! cargo test -p gufo-qwen38-flash-next --features models --test prompt_fixtures -- --ignored

#![cfg(feature = "models")]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::PathBuf;

use common::trunk_path;
use gufo_core::qwen_tokenizer::QwenTokenizer;
use gufo_qwen38_flash_next::weights::GgufFiles;

const LENGTHS: [usize; 3] = [12, 50, 2600];

#[test]
#[ignore = "writes fixtures"]
fn record_prompt_fixtures() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let source = std::env::var_os("GUFO_FLASH_NEXT_PROMPT_TEXT")
        .map_or_else(|| manifest.join("../../../docs/development/DESIGN.md"), PathBuf::from);
    let out = std::env::var_os("GUFO_FLASH_NEXT_FIXTURES")
        .map_or_else(|| manifest.join("../../../target/flash-next"), PathBuf::from);
    let text =
        std::fs::read_to_string(&source).unwrap_or_else(|e| panic!("{}: {e}", source.display()));
    let files = GgufFiles::open(&trunk_path()).unwrap();
    let shards = files.parse().unwrap();
    let tokenizer = QwenTokenizer::from_gguf(&shards[0]).unwrap();
    let tokens = tokenizer.encode_text(&text);
    let longest = LENGTHS[LENGTHS.len() - 1];
    assert!(tokens.len() >= longest, "{}: {} tokens", source.display(), tokens.len());
    std::fs::create_dir_all(&out).unwrap();
    for n in LENGTHS {
        let bytes: Vec<u8> = tokens[..n].iter().flat_map(|&token| token.to_le_bytes()).collect();
        let path = out.join(format!("prompt{n}.bin"));
        std::fs::write(&path, bytes).unwrap();
        eprintln!("{}: {n} tokens from {}", path.display(), source.display());
    }
}
