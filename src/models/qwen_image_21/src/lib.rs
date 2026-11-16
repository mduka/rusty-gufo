//! Qwen-Image-2.1 on gfx1151: a port of the C++ engine in Gufo v0.34.0's
//! `src/models/qwen_image_21` (`model.hpp`) with the same numerical
//! contract, so a request replays the C++ image bit for bit
//! (tests/parity.rs). The same engine runs the eight-step
//! Qwen-Image-2.1-Turbo checkpoint and merges LoRA adapters per request.
//!
//! - [`weights`], [`tokenizer`]: the Diffusers directory and its tokenizer;
//! - [`image`]: decoding, PNG encoding, resizing, validation, the
//!   schedules;
//! - [`lora`]: adapter files and the transformer modules they patch;
//! - [`random`]: the request's noise (`std::mt19937_64` and libstdc++'s
//!   normal distribution);
//! - [`runtime`], [`pipeline`]: the device operators and the generation
//!   ([`Model`]).

#![forbid(unsafe_code)]

mod host;
pub mod image;
pub mod lora;
pub mod pipeline;
pub mod random;
pub mod runtime;
pub mod tokenizer;
pub mod weights;

pub use image::{Image, Lora, LoraInfo, Request, SamplingConfig};
pub use pipeline::{Generation, Metrics, Model};
pub use runtime::Observer;
