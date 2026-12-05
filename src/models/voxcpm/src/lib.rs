//! VoxCPM2 (OpenBMB) text-to-speech on gfx1151: the host code of the C++
//! VoxCPM extension for Gufo
//! ([gufo-extensions/voxcpm](https://github.com/gufo-extensions/voxcpm),
//! `0941cd1`) in Rust, calling the same kernels in the same order with the
//! same rounding boundaries; comments that cite a C++ file mean that tree.

#![forbid(unsafe_code)]

pub mod config;
pub mod gemm;
pub mod generator;
pub mod matrix;
pub mod model_files;
pub mod probe;
pub mod safetensors;
pub mod synthesis;
pub mod text;
pub mod tokenizer;
pub mod torch_checkpoint;
pub mod transformer;
pub mod tts;
pub mod vae;
pub mod weights;

/// The weights `gufo model install` downloads for this model (`models.json`):
/// the name, version and "models" entries of the `extension.json` of the voxcpm
/// extension 0.1.1 (`46bee8f`), and its `models.lock.json`, which pins every
/// file's revision, size and SHA-256.
pub const MODEL_MANIFEST: &str = include_str!("../models.json");
/// See [`MODEL_MANIFEST`].
pub const MODEL_LOCK: &str = include_str!("../models.lock.json");
