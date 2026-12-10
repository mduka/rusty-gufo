//! MiniMax H3 FL2VA on gfx1151: a port of Gufo v0.40.0's
//! `src/models/minimax_h3` (`37f2000f`) with the same numerical contract, so
//! a request replays the C++ build's latents, frames and audio bit for bit.
//! Text, and optionally first and last keyframes, become a 24 fps video with
//! stereo audio: a Qwen3-VL prompt encoder, a 50-block DiT denoised by Euler
//! steps, the VisualVAE and AudioVAE decoders and an MP4 muxed by the
//! `ffmpeg` executable. The device code is Gufo's (`kernels`, from the `.hip`
//! sources beside this crate); everything on the host is Rust.
//!
//! Modules (upstream file, owning work package of the port plan):
//!
//! - [`runtime`], [`residency`]: the model inventory, the source manifest
//!   check, tensor phases and their device residency (`runtime.cpp`,
//!   `runtime_hip.cpp`; WP1);
//! - [`tokenizer`], [`sampling`]: the prompt tokenizer, geometry, schedules,
//!   layouts, noise and Euler plans (`tokenizer.cpp`, `sampling.cpp`; WP1);
//! - [`presentation`], [`prompt_encoder`], [`vision_tower`],
//!   [`image_processor`]: the prompt and keyframe encoders
//!   (`prompt_encoder.{cpp,hip}`, `vision_tower.hip`, `image_processor.cpp`;
//!   WP2);
//! - [`dit`]: one DiT block (`dit.{cpp,hip}`; WP3);
//! - [`denoiser`]: the text refiner, modulation, heads and the Euler loop
//!   (`denoiser.{cpp,hip}`; WP4);
//! - [`conditioning`], [`video_vae_encoder`], [`video_vae`], [`audio_vae`]:
//!   keyframe latents and the decoders (`conditioning.cpp`,
//!   `video_vae_encoder.{cpp,hip}`, `video_vae.{cpp,hip}`,
//!   `audio_vae.{cpp,hip}`; WP5);
//! - [`generation`], [`presets`], [`diagnostics`], [`media`],
//!   [`video_model`]: the pipeline, presets, diagnostic dumps, the MP4 and
//!   the model of `gufo video` and `gufo serve video` (`generation.cpp`,
//!   `media.cpp`, `provider.cpp`, `extension.cpp`; WP6).
//!
//! Package S1 of the plan adds the shared types and every public signature
//! to these modules; the work packages fill them in.

#![forbid(unsafe_code)]

pub mod audio_vae;
pub mod conditioning;
pub mod denoiser;
pub mod diagnostics;
pub mod dit;
pub mod generation;
pub mod image_processor;
pub mod media;
pub mod presentation;
pub mod presets;
pub mod prompt_encoder;
pub mod residency;
pub mod runtime;
pub mod sampling;
pub mod tokenizer;
pub mod video_model;
pub mod video_vae;
pub mod video_vae_encoder;
pub mod vision_tower;

pub use runtime::{CancelCheck, Error, Result};
pub use video_model::MinimaxH3;

/// The weights `gufo model install` downloads for this model (`models.json`):
/// the name, version and "models" entries of Gufo v0.40.0's
/// `src/models/minimax_h3/extension.json`, and its `models.lock.json`, which
/// pins every file's revision, size and SHA-256.
pub const MODEL_MANIFEST: &str = include_str!("../models.json");
/// See [`MODEL_MANIFEST`].
pub const MODEL_LOCK: &str = include_str!("../models.lock.json");

/// Gufo v0.40.0's `MINIMAX_H3_FL2VA_BF16.source-manifest.json`, byte for byte
/// (SHA-256 `00a83367b87017f1f3d5547a963b20567a46d7aea44f0aac495c816147720d89`):
/// every file of the pinned FL2VA checkpoint with its size and SHA-256 and
/// every tensor with its shard, dtype, shape and byte range, which the
/// inventory checks a model root against ([`runtime`]). Embedded, where Gufo
/// installs it as data (`GUFO_H3_SOURCE_MANIFEST`).
pub const SOURCE_MANIFEST: &[u8] = include_bytes!("../MINIMAX_H3_FL2VA_BF16.source-manifest.json");
