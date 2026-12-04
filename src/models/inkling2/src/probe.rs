//! Model detection (`probe.{hpp,cpp}`): strict and GPU-free. A file is
//! Inkling 2 Mini only when its hyper-parameters, tensors, shapes and types
//! are all the ones the loader binds; binding is the probe, so a file this
//! accepts is a file the loader accepts. It only indexes the mapping (and
//! widens BF16 small tensors), so it stays cheap.

use std::path::Path;

use gufo_core::gguf::Gguf;

use crate::weights::Inkling2Weights;

/// `ProbeInkling2Gguf` with its reason: `Err` says why the GGUF parsed from
/// `file` is not one the loader binds.
pub fn probe_inkling2_gguf(gguf: &Gguf<'_>, file: &[u8]) -> Result<(), String> {
    Inkling2Weights::bind(gguf, file).map(|_| ())
}

/// `model_root` is an Inkling 2 Mini GGUF file (`ProbeInkling2`). A split
/// set is not opened: only its first file's tensors are seen, so it is
/// refused.
pub fn probe_inkling2(model_root: &Path) -> bool {
    if !model_root.is_file() {
        return false;
    }
    gufo_hip::MappedFile::open(model_root)
        .ok()
        .and_then(|file| {
            let gguf = Gguf::parse(file.bytes()).ok()?;
            Some(probe_inkling2_gguf(&gguf, file.bytes()).is_ok())
        })
        .unwrap_or(false)
}
