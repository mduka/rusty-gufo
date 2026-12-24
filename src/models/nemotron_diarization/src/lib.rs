//! Nemotron 3 Diarization (NVIDIA): who speaks when, for up to eight
//! speakers numbered in order of arrival, one probability per speaker every
//! 10 ms. A port of transformers' `Nemotron3DiarizationForAudioFrameClassification`
//! (Apache-2.0, see licenses/transformers.txt), itself NVIDIA NeMo's
//! streaming Sortformer; Gufo has no such model. The front end, the weight
//! loader and the matrix-core products are Nemotron 3.5 ASR's.

#![forbid(unsafe_code)]

pub mod cache;
pub mod config;
pub mod diarizer;
pub mod model;
pub mod probe;
pub mod turns;

/// The weights `gufo model install` downloads for this model (`models.json`).
pub const MODEL_MANIFEST: &str = include_str!("../models.json");
/// The revision, sizes and SHA-256 of [`MODEL_MANIFEST`]'s files.
pub const MODEL_LOCK: &str = include_str!("../models.lock.json");
