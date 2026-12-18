//! Qwen3-TTS 12Hz 1.7B (CustomVoice, VoiceDesign and Base) on gfx1151: the
//! host code of Gufo v0.34.0's `src/models/qwen3_tts` in Rust, calling the
//! same kernels in the same order with the same rounding boundaries
//! (docs/development/PARITY.md), with Gufo v0.42.0's continuous batching
//! of concurrent requests (`worker.rs`).

#![forbid(unsafe_code)]

pub mod audio;
pub mod bf16;
pub mod checkpoint;
pub mod config;
pub mod decoder;
pub mod encoders;
pub mod features;
pub mod prefix_cache;
pub mod prompt;
pub mod sampling;
pub mod synthesis;
pub mod talker;
pub mod tokenizer;
pub mod tts;
pub mod weights;
mod worker;

/// The weights `gufo model install` downloads for this model (`models.json`):
/// the name, version and "models" entries of Gufo v0.36.0's
/// `src/models/qwen3_tts/extension.json`, and its `models.lock.json`, which
/// pins every file's revision, size and SHA-256.
pub const MODEL_MANIFEST: &str = include_str!("../models.json");
/// See [`MODEL_MANIFEST`].
pub const MODEL_LOCK: &str = include_str!("../models.lock.json");
