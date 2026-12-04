//! Thinking Machines' Inkling 2 Mini (`gguf:inkling2_loop`): the 26B mixture
//! of experts with NVFP4 experts, its BF16 vision projector and the DSpark and
//! DFlash2 drafters. Ported from Gufo v0.39.0's `src/models/inkling2`, which
//! started as the MIT-licensed `headbouyJB/inkling2-gufo` extension
//! (`8bb6cd5`, [`LICENSE.inkling2`](../LICENSE.inkling2)); comments that cite
//! a C++ file mean Gufo v0.39.0's tree.

#![forbid(unsafe_code)]

pub mod config;
pub mod continuation;
pub mod device_weights;
pub mod drafter;
pub mod dspark_policy;
pub mod engine;
pub mod probe;
pub mod runner;
pub mod state_layout;
pub mod text;
pub mod vision;
pub mod weights;

/// The weights `gufo model install` downloads for this model (`models.json`):
/// the name, version and "models" entries of Gufo v0.39.0's
/// `src/models/inkling2/extension.json`, and its `models.lock.json`, which
/// pins every file's revision, size and SHA-256.
pub const MODEL_MANIFEST: &str = include_str!("../models.json");
/// See [`MODEL_MANIFEST`].
pub const MODEL_LOCK: &str = include_str!("../models.lock.json");
