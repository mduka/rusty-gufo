//! DeepSeek V4 Flash text generation on gfx1151: the C++ DS4 engine's host
//! code (Gufo v0.34.0's `src/models/deepseek_v4_flash`) in Rust, over the
//! kernels of `gufo-deepseek-v4-flash-kernels`.

#![forbid(unsafe_code)]

pub mod chat_template;
pub mod config;
pub mod continuation;
pub mod dspark_model;
pub mod dspark_policy;
pub mod dspark_sampler;
pub mod engine;
pub mod gguf;
pub mod graph;
pub mod llm_engine;
pub mod runner;
pub mod session;
pub mod shape;
pub mod tokenizer;
pub mod weights;

/// The weights `gufo model install` downloads for this model (`models.json`):
/// the name, version and "models" entries of Gufo v0.36.0's
/// `src/models/deepseek_v4_flash/extension.json`, and its `models.lock.json`,
/// which pins every file's revision, size and SHA-256.
pub const MODEL_MANIFEST: &str = include_str!("../models.json");
/// See [`MODEL_MANIFEST`].
pub const MODEL_LOCK: &str = include_str!("../models.lock.json");
