//! Recognizing a model directory.

use std::path::Path;

use crate::config::{is_supported, load_config};

/// `root` is a Hugging Face directory of Nemotron 3 Diarization whose
/// configuration the kernels support.
pub fn probe(root: &Path) -> bool {
    root.is_dir() && load_config(root).is_ok_and(|config| is_supported(&config).is_ok())
}
