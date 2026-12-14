//! The serving options of Qwen3.8-Flash-Next and what claims its artifacts
//! (`ProbeFlashNext`); the `qwen4exp` engine's runner loads them
//! ([`gufo_qwen4exp::runner`]).

use std::path::Path;

use gufo_core::gguf::Gguf;
pub use gufo_qwen4exp::runner::*;

/// Whether the model at `path` is a Flash-Next (`qwen4exp`) artifact; its
/// chat template is checked when the model loads. Qwen4-35B-A3B shares the
/// architecture at a 2048-wide stream and has its own crate
/// (`gufo-qwen4-35b-a3b`): only this model's width is claimed
/// (`ProbeFlashNextGguf`).
pub fn supports(path: &Path) -> bool {
    let Ok(file) = gufo_hip::MappedFile::open(path) else {
        return false;
    };
    Gguf::parse(file.bytes()).is_ok_and(|gguf| {
        gguf.string("general.architecture") == Some(b"qwen4exp")
            && gguf.u32("qwen4exp.embedding_length").is_none_or(|width| width == 2560)
    })
}
