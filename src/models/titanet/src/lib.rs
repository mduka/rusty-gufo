//! TitaNet Large (NVIDIA): a voice as 192 numbers, its print. The cosine of
//! two prints says whether the same person speaks, whatever they say. A port
//! of NVIDIA NeMo's network (Apache-2.0, see licenses/NeMo.txt); Gufo has no
//! such model. The front end and the matrix-core products are Nemotron 3.5
//! ASR's, the checkpoint reader and what surrounds the network ReDimNet2+'s.

#![forbid(unsafe_code)]

pub mod features;
pub mod model;
pub mod prints;

/// The weights `gufo model install` downloads for this model (`models.json`).
pub const MODEL_MANIFEST: &str = include_str!("../models.json");
/// The revision, sizes and SHA-256 of [`MODEL_MANIFEST`]'s files.
pub const MODEL_LOCK: &str = include_str!("../models.lock.json");
