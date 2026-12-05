//! OmniVoice (k2-fsa) text-to-speech on gfx1151: the host code of the C++
//! OmniVoice extension for Gufo
//! ([gufo-extensions/omnivoice](https://github.com/gufo-extensions/omnivoice),
//! `4bf376c`) in Rust, calling the same kernels in the same order with the
//! same rounding boundaries; comments that cite a C++ file mean that tree.

#![forbid(unsafe_code)]

pub mod audio;
pub mod codec;
mod codec_encoder;
pub mod config;
pub mod decoding;
pub mod gemm;
pub mod generator;
pub mod languages;
pub mod probe;
pub mod prompt;
pub mod safetensors;
pub mod synthesis;
pub mod text;
pub mod tokenizer;
pub mod tts;
pub mod unicode;

/// The weights `gufo model install` downloads for this model (`models.json`):
/// the name, version and "models" entries of the `extension.json` of the
/// omnivoice extension 0.2.1 (`3398d87`), and its `models.lock.json`, which
/// pins every file's revision, size and SHA-256.
pub const MODEL_MANIFEST: &str = include_str!("../models.json");
/// See [`MODEL_MANIFEST`].
pub const MODEL_LOCK: &str = include_str!("../models.lock.json");
