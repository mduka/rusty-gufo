//! Qwen3-ASR-1.7B: recorded audio in, transcript out, on one gfx1151 device.
//!
//! The CPU frontend (audio decoding, resampling, log-mel features), tokenizer
//! and prompt reproduce the C++ engine bit for bit; the audio encoder and text
//! decoder drive the HIP kernels of `gufo-qwen3-asr-kernels` in the same order
//! and with the same hipBLASLt policy, so the generated token IDs match the
//! C++ path exactly.

#![forbid(unsafe_code)]

pub mod asr;
pub mod audio;
pub mod config;
pub mod decoder;
pub mod encoder;
pub mod gemm;
pub mod live;
pub mod live_text;
pub mod prompt;
pub mod safetensors;
pub mod tokenizer;
pub mod transcriber;
pub mod weights;

pub use live::LiveSession;
pub use transcriber::{
    Audio, MAX_LIVE_SESSIONS, Request, Timings, TranscribeError, Transcriber, Transcription,
};

/// The weights `gufo model install` downloads for this model (`models.json`):
/// the name, version and "models" entries of Gufo v0.36.0's
/// `src/models/qwen3_asr/extension.json`, and its `models.lock.json`, which
/// pins every file's revision, size and SHA-256.
pub const MODEL_MANIFEST: &str = include_str!("../models.json");
/// See [`MODEL_MANIFEST`].
pub const MODEL_LOCK: &str = include_str!("../models.lock.json");
