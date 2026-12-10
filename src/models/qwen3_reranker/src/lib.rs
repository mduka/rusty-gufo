//! Qwen3-Reranker-0.6B (`Qwen/Qwen3-Reranker-0.6B`): BF16 safetensors
//! relevance scores of query and document pairs on gfx1151, the model of
//! `gufo serve rerank` (`gufo-ext-rerank`). Gufo v0.40.0's
//! `src/models/qwen3_reranker`.
//!
//! | Module | Content |
//! | --- | --- |
//! | `config` | `config.json`, the supported geometry |
//! | `probe` | which directories are a Qwen3-Reranker checkpoint |
//! | `prompt` | the model card's template and its tokenization |
//! | `plan` | the packed attention plan of a micro-batch |
//! | `engine` | weights, device buffers and the packed forward pass |
//! | `runner` | the model of `gufo serve rerank` |

#![forbid(unsafe_code)]

pub mod config;
pub mod engine;
pub mod plan;
pub mod probe;
pub mod prompt;
pub mod runner;

pub use config::ModelConfig;
pub use probe::{probe, resolve};
pub use runner::Qwen3Reranker;

/// The model identifier a client may send as `model` (`ModelId`).
pub const MODEL_ID: &str = "qwen3-reranker-0.6b";

/// The weights `gufo model install` offers, as Gufo's extension manifest and
/// lock declare them.
pub const MODEL_MANIFEST: &str = include_str!("../models.json");
/// See [`MODEL_MANIFEST`].
pub const MODEL_LOCK: &str = include_str!("../models.lock.json");
