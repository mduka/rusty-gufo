//! Qwen3.8-Flash-Next (`qwen4exp`) on gfx1151, a port of the C++ package in
//! Gufo v0.34.0's `src/models/qwen38_flash_next`: four hyper-connection
//! residual streams, Gated DeltaNet layers with a sparse-attention layer
//! every fourth, 512 routed experts plus a shared one, the PLE n-gram
//! embedding read from disk, and the MTP draft block of a sidecar GGUF.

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
pub mod rope_scaling;
mod routes;
pub mod runner;
pub mod snapshot;
pub mod state;
pub mod weights;

/// The weights `gufo model install` downloads for this model (`models.json`):
/// the name, version and "models" entries of Gufo v0.36.0's
/// `src/models/qwen38_flash_next/extension.json`, and its `models.lock.json`,
/// which pins every file's revision, size and SHA-256.
pub const MODEL_MANIFEST: &str = include_str!("../models.json");
/// See [`MODEL_MANIFEST`].
pub const MODEL_LOCK: &str = include_str!("../models.lock.json");

/// One whole-model load at a time among the library's GPU tests: `cargo test`
/// runs them on parallel threads, and two Flash-Next loads exceed the
/// device's memory (the machine stalled on 2026-12-09).
#[cfg(all(test, feature = "gpu"))]
pub(crate) static MODEL_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());
