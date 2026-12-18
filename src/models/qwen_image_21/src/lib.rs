//! Qwen-Image-2.1 on gfx1151: a port of the C++ engine in Gufo v0.35.0's
//! `src/models/qwen_image_21` (`model.hpp`) with the same numerical
//! contract, so a request replays the C++ image bit for bit
//! (tests/parity.rs). The same engine runs the eight-step
//! Qwen-Image-2.1-Turbo checkpoint, merges LoRA adapters per request, and
//! runs true classifier-free guidance, image to image, inpainting with a
//! mask and multi-reference edits whose condition caches fit into the free
//! GPU memory.
//!
//! - [`weights`], [`tokenizer`]: the Diffusers directory and its tokenizer;
//! - [`image`]: decoding, PNG encoding, resizing, validation, the
//!   inpainting token mask, the schedules;
//! - [`lora`]: adapter files and the transformer modules they patch;
//! - [`memory`]: the device memory checks of large requests;
//! - [`random`]: the request's noise (`std::mt19937_64` and libstdc++'s
//!   normal distribution);
//! - [`runtime`], [`pipeline`]: the device operators and the generation
//!   ([`Model`]);
//! - [`image_model`]: the model of `gufo serve image` (`gufo-ext-image`).

#![forbid(unsafe_code)]

mod host;
pub mod image;
pub mod image_model;
pub mod lora;
pub mod memory;
pub mod pipeline;
pub mod random;
pub mod runtime;
pub mod tokenizer;
pub mod weights;

pub use image::{Image, Lora, LoraInfo, Mask, Request, SamplingConfig};
pub use memory::{DeviceMemory, MemoryEvent};
pub use pipeline::{GenerateError, Generation, Metrics, Model};
pub use runtime::Observer;

/// The weights `gufo model install` downloads for this model (`models.json`):
/// the name, version and "models" entries of Gufo v0.36.0's
/// `src/models/qwen_image_21/extension.json`, and its `models.lock.json`, which
/// pins every file's revision, size and SHA-256.
pub const MODEL_MANIFEST: &str = include_str!("../models.json");
/// See [`MODEL_MANIFEST`].
pub const MODEL_LOCK: &str = include_str!("../models.lock.json");
