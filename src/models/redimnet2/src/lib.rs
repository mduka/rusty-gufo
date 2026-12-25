//! ReDimNet2+ (LAB260): a voice as 192 numbers, its print. The cosine of two
//! prints says whether the same person speaks, whatever they say. A port of
//! the authors' PyTorch network (MIT, see licenses/redimnet2.txt); Gufo has
//! no such model. The matrix-core products are Nemotron 3.5 ASR's, the
//! attention Nemotron 3 Diarization's.

#![forbid(unsafe_code)]

pub mod checkpoint;
pub mod config;
pub mod dense;
pub mod features;
pub mod model;
pub mod passes;
pub mod prints;

/// The weights `gufo model install` downloads for this model (`models.json`).
pub const MODEL_MANIFEST: &str = include_str!("../models.json");
/// The revision, sizes and SHA-256 of [`MODEL_MANIFEST`]'s files.
pub const MODEL_LOCK: &str = include_str!("../models.lock.json");
