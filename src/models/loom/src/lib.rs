//! Loom packages: the text models published by loom-fun, compiled for AMD's
//! Loom and served on Loom's own kernels and driver (libamdf over KFD), with
//! no ROCm. The port of Gufo v0.36.0's `src/models/loom` (Gufo #1315, which
//! started as the community loom-gufo-extension 0.3.6) with its changes
//! through v0.44.0, built into rusty-gufo as a model crate rather than an
//! extension.
//!
//! - [`probe`]: a directory (or its model.json) is a Loom text package.
//! - [`load`]: opens a package on the Loom runtime ([`gufo_loom_embed`],
//!   loaded with `dlopen` on first use) as a [`LoomRunner`], the ordinary
//!   text runner the server, scheduler and component cache drive.
//! - [`package`]: the preset for this GPU and parameter files found by
//!   origin (`loom_package.hpp`).
//! - [`model_source`]: `gufo model install loom-fun/<NAME>`
//!   (`loom_source.hpp`).
//!
//! A process that loads a Loom package makes no HIP call: libamdf and ROCr
//! cannot share the GPU in one process (Gufo's provider declares
//! `serving.hip: false`), so a Loom model never shares a server with a HIP
//! model.

#![forbid(unsafe_code)]

mod cache;
pub mod chat;
pub mod dialect;
#[cfg(test)]
mod fake;
mod model;
pub mod package;
mod runner;
#[cfg(test)]
mod runner_tests;
pub mod source;
mod state;
pub mod tool_scan;

pub use gufo_loom_embed as embed;
pub use model::{LoomModel, LoomOptions, SpeculativeBackend, probe};
pub use runner::{LoomRunner, load};
pub use source::model_source;
pub use state::{LoomPromptContext, LoomState};

/// The version of Gufo's Loom extension this crate ports (`extension.json`),
/// recorded with installed models.
pub const EXTENSION_VERSION: &str = "0.3.6";

pub(crate) type Error = gufo_core::text::Error;
