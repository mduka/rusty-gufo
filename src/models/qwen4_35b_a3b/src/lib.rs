//! Qwen4-35B-A3B (`qwen4exp`, 2,048 wide) on gfx1151, a port of the C++
//! package in Gufo v0.40.0's `src/models/qwen4_35b_a3b`: four
//! hyper-connection residual streams, Gated DeltaNet layers with a
//! sparse-attention layer every fourth, 256 routed experts plus a shared
//! one, the PLE n-gram embedding read from disk, and the MTP draft block of
//! the model file or of a sidecar GGUF. The engine is Qwen3.8-Flash-Next's
//! (`gufo-qwen38-flash-next`) at this model's geometry, with the formats of
//! its GGUF conversions re-encoded on upload.

#![forbid(unsafe_code)]

pub mod batch;
mod borrowed;
pub mod checkpoint;
pub mod config;
pub mod continuation;
pub mod device;
pub mod dflash2;
pub mod dflash2_policy;
pub mod engine;
pub mod executor;
mod forward;
pub mod llm_engine;
pub mod lookup;
pub mod mtp;
pub mod ngram;
pub mod policy;
mod reencode;
pub mod rope_scaling;
mod routes;
pub mod runner;
pub mod snapshot;
pub mod state;
pub mod weights;

/// The weights `gufo model install` downloads for this model (`models.json`):
/// the name, version and "models" entries of Gufo v0.40.0's
/// `src/models/qwen4_35b_a3b/extension.json`, and its `models.lock.json`,
/// which pins every file's revision, size and SHA-256.
pub const MODEL_MANIFEST: &str = include_str!("../models.json");
/// See [`MODEL_MANIFEST`].
pub const MODEL_LOCK: &str = include_str!("../models.lock.json");

/// One whole-model load at a time among the library's GPU tests: `cargo test`
/// runs them on parallel threads, and two Flash-Next loads exceed the
/// device's memory (the machine stalled on 2026-12-09).
#[cfg(all(test, feature = "gpu"))]
pub(crate) static MODEL_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());
