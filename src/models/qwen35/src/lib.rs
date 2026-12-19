//! The `qwen35` architecture (Qwen3.8 27B and the dense Qwen3.5 checkpoints)
//! on one gfx1151 device: hybrid Gated DeltaNet and gated attention layers
//! with a dense feed-forward, native MTP and the DFlash2 draft.
//!
//! Weights, device state and the forward pass drive the HIP kernels of
//! `gufo-qwen-kernels` in the order and with the arguments of the C++ engine
//! (`src/models/qwen/hip`), so logits and token IDs match it bit for bit. The
//! chat template and the vision encoder come from `gufo-qwen`.

#![forbid(unsafe_code)]

mod arena;
mod batch;
pub mod config;
pub mod continuation;
mod decode;
pub mod dflash;
pub mod engine;
mod kv_copy;
pub mod llm_engine;
pub mod lora;
pub mod mtp;
mod pack;
pub mod persistent;
mod prefill;
pub mod prefill_groups;
pub mod routes;
pub mod runner;
pub mod speculative;
pub mod verifier;
mod verify;
pub mod weights;

pub use arena::{
    KV_TILE_ROWS, MAX_PROMPT_BATCH, MAX_TARGET_TAPS, MAX_VERIFY_ROWS, declare_state, kv_bytes,
};
pub use config::ModelConfig;
pub use engine::{Engine, Model, Session, Snapshot, Verification, VerifyRequest};
pub use speculative::{Speculative, Step};
pub use weights::Weights;

/// The weights `gufo model install` downloads for this model (`models.json`):
/// the name, version and "models" entries of Gufo v0.36.0's
/// `src/models/qwen/extension.json` (Qwen3.8 27B), and its `models.lock.json`,
/// which pins every file's revision, size and SHA-256.
pub const MODEL_MANIFEST: &str = include_str!("../models.json");
/// See [`MODEL_MANIFEST`].
pub const MODEL_LOCK: &str = include_str!("../models.lock.json");
