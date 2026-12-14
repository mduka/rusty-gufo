//! Qwen4-35B-A3B (`qwen4exp`, 2,048 wide) on gfx1151, a port of Gufo
//! #1628's `src/models/qwen4_35b_a3b`: the model's traits ([`TRAITS`]) and
//! probe on the shared `qwen4exp` engine (`gufo-qwen4exp`), which runs its
//! operator table ([`OPS`], `gufo-qwen4-35b-a3b-kernels`): 40 layers, 256
//! routed experts plus a shared one, the MTP draft block of the model file
//! or of a sidecar GGUF, and the formats of its GGUF conversions re-encoded
//! on upload. The engine's modules are re-exported as this crate's.

#![forbid(unsafe_code)]

pub use gufo_qwen4_35b_a3b_kernels::OPS;
pub use gufo_qwen4exp::{
    batch, checkpoint, config, continuation, device, dflash2, dflash2_policy, engine, executor,
    lookup, model_traits, mtp, ngram, policy, rope_scaling, snapshot, state, weights,
};

pub mod llm_engine;
pub mod runner;
mod traits;

pub use traits::TRAITS;

use engine::ModelOptions;

/// [`ModelOptions`] with this model's traits and operator table, for
/// `..model_options()` in the options a caller sets.
pub fn model_options() -> ModelOptions {
    ModelOptions { traits: Some(&TRAITS), ops: Some(&OPS), ..ModelOptions::default() }
}

/// The weights `gufo model install` downloads for this model (`models.json`):
/// the name, version and "models" entries of Gufo v0.40.0's
/// `src/models/qwen4_35b_a3b/extension.json`, and its `models.lock.json`,
/// which pins every file's revision, size and SHA-256.
pub const MODEL_MANIFEST: &str = include_str!("../models.json");
/// See [`MODEL_MANIFEST`].
pub const MODEL_LOCK: &str = include_str!("../models.lock.json");
