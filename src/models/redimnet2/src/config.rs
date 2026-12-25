//! The network's shape. The checkpoint's `config.json` names the variant and
//! leaves the rest to the authors' code; the weights' shapes confirm it.

use std::path::Path;

use gufo_core::json;

use crate::features::{BINS, HOP, SAMPLE_RATE};

/// The weights inside the model directory.
pub const WEIGHTS: &str = "pytorch_model_fsdp.bin";
/// Values of a print.
pub const EMBEDDING: usize = 192;
/// Channels of the first image `[frames][BINS][STEM]`, whose bins and
/// channels every stage trades for each other: a frame keeps
/// [`COLUMNS`] values.
pub const STEM: usize = 64;
/// Values per frame between the stages.
pub const COLUMNS: usize = BINS * STEM;
/// Channels of the pooled image.
pub const POOLED_CHANNELS: usize = 224;
/// Width of the pooling's attention.
pub const POOL_WIDTH: usize = 128;
/// Heads of a stage's attention.
pub const HEADS: usize = 4;
/// Taps of a stage's convolutions over time.
pub const TAPS: [usize; 4] = [7, 19, 31, 59];

/// One stage: residual blocks over an image, then a small network over time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stage {
    /// Bins and frames the stage merges into one.
    pub bin_step: usize,
    pub frame_step: usize,
    /// Residual blocks and their channels.
    pub blocks: usize,
    pub channels: usize,
    /// Values per frame of the network over time.
    pub width: usize,
}

/// The stages of variant B6.
pub const STAGES: [Stage; 6] = [
    Stage { bin_step: 1, frame_step: 1, blocks: 3, channels: 192, width: 72 },
    Stage { bin_step: 2, frame_step: 1, blocks: 4, channels: 256, width: 72 },
    Stage { bin_step: 1, frame_step: 2, blocks: 5, channels: 256, width: 96 },
    Stage { bin_step: 2, frame_step: 1, blocks: 5, channels: 256, width: 96 },
    Stage { bin_step: 1, frame_step: 2, blocks: 4, channels: 192, width: 144 },
    Stage { bin_step: 2, frame_step: 1, blocks: 3, channels: 256, width: 192 },
];

/// Frames all stages together merge into one: a pass takes a multiple.
pub const FRAME_STEP: usize = 4;
/// Bins of the last stage's image.
pub const LAST_BINS: usize = 9;

/// Whether `config.json` describes the network above.
pub fn check(config: &str) -> Result<(), String> {
    let root = json::parse(config.as_bytes()).map_err(|error| format!("config.json: {error}"))?;
    if root.member_str("model_type", "") != "redimnet2" {
        return Err("config.json model_type is not redimnet2".into());
    }
    let variant = root.member_str("model_name", "");
    if variant != "b6" {
        return Err(format!("ReDimNet2 variant \"{variant}\" is not supported, only b6"));
    }
    for (name, expected) in
        [("embed_dim", EMBEDDING), ("sample_rate", SAMPLE_RATE), ("hop_length", HOP)]
    {
        let found = root.member_size(name, 0);
        if found != expected {
            return Err(format!("config.json {name} is {found}, expected {expected}"));
        }
    }
    Ok(())
}

/// [`check`] of a model directory.
pub fn check_directory(root: &Path) -> Result<(), String> {
    let path = root.join("config.json");
    let text =
        std::fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    check(&text)
}
