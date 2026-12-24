//! Nemotron 3.5 ASR Streaming 0.6B (NVIDIA): cache-aware FastConformer
//! encoder, language prompt and RNN-T transducer, from the Hugging Face
//! directory. A port of the Nemotron ASR Gufo extension
//! (gufo-extensions/nemotron_asr c256b69, version 0.1.2); its HIP kernels
//! are used verbatim.

#![forbid(unsafe_code)]

pub mod asr;
pub mod config;
pub mod features;
pub mod language;
pub mod live;
pub mod model;
pub mod probe;
pub mod resampler;
pub mod safetensors;
pub mod times;
pub mod tokenizer;
pub mod weights;

/// The weights `gufo model install` downloads for this model (`models.json`):
/// the name, version and "models" entries of the `extension.json` of the
/// nemotron_asr extension 0.2.0 (`82f9925`), and its `models.lock.json`, which
/// pins every file's revision, size and SHA-256.
pub const MODEL_MANIFEST: &str = include_str!("../models.json");
/// See [`MODEL_MANIFEST`].
pub const MODEL_LOCK: &str = include_str!("../models.lock.json");
