//! Encodes NUL-separated texts with the Qwen tokenizer of a GGUF file and
//! prints one line of token IDs per text, like
//! `src/core/tests/reference/icu_tokenizer_check.cpp encode`:
//! cargo run --release -p gufo-core --example encode -- MODEL.gguf TEXTS

use std::io::Read;
use std::path::{Path, PathBuf};

use gufo_core::gguf::Gguf;
use gufo_core::qwen_tokenizer::QwenTokenizer;

fn main() -> Result<(), String> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [model, texts] = args.as_slice() else {
        return Err("usage: encode MODEL.gguf TEXTS".into());
    };
    let metadata = metadata(model)?;
    let tokenizer = QwenTokenizer::from_gguf(&Gguf::parse(&metadata)?)?;
    let all = std::fs::read_to_string(texts).map_err(|e| e.to_string())?;
    for text in all.split('\0') {
        let ids: Vec<String> = tokenizer.encode(text).iter().map(u32::to_string).collect();
        println!("{} ", ids.join(" "));
    }
    Ok(())
}

/// The metadata of the GGUF at `path`, which holds the tokenizer, without
/// mapping the file: its first 64 MiB as a tensorless GGUF.
fn metadata(path: &Path) -> Result<Vec<u8>, String> {
    let error = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .map_err(error)?
        .take(64 << 20)
        .read_to_end(&mut bytes)
        .map_err(error)?;
    // The tensor count follows the magic and the version.
    if let Some(count) = bytes.get_mut(8..16) {
        count.fill(0);
    }
    Ok(bytes)
}
