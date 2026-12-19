//! The `qwen4exp` engine on gfx1151, a port of Gufo #1628's
//! `src/families/qwen/qwen4exp_engine`: four hyper-connection residual
//! streams, Gated DeltaNet layers with a sparse-attention layer every
//! fourth, routed experts plus a shared one, the PLE n-gram embedding read
//! from disk, the MTP draft block of the model file or of a sidecar GGUF,
//! and the DFlash2 drafter, with the formats of the models' GGUF
//! conversions re-encoded on upload. It runs Qwen3.8-Flash-Next
//! (`gufo-qwen38-flash-next`) and Qwen4-35B-A3B (`gufo-qwen4-35b-a3b`): each
//! model's crate passes its traits ([`model_traits::ModelTraits`]) and its
//! kernel crate's operator table ([`gufo_qwen4exp_kernels::Qwen4expOps`]).

#![forbid(unsafe_code)]

pub mod batch;
mod borrowed;
pub mod c12;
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
pub mod lora;
pub mod model_traits;
pub mod mtp;
pub mod ngram;
pub mod policy;
mod reencode;
pub mod rope_scaling;
mod routes;
pub mod runner;
pub mod script_extension;
pub mod snapshot;
pub mod state;
pub mod storage;
pub mod weights;

/// One whole-model load at a time among the library's GPU tests: `cargo test`
/// runs them on parallel threads, and two Flash-Next loads exceed the
/// device's memory (the machine stalled on 2026-12-09).
#[cfg(all(test, feature = "gpu"))]
pub(crate) static MODEL_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(all(test, feature = "gpu"))]
pub(crate) mod test_models;
