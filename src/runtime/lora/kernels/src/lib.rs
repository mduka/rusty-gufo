//! The kernels of request-scoped text adapters (`src/runtime/lora`, Gufo
//! #1536, #1978): low-rank (LoRA) updates beside a projection, the finite
//! check of adapted logits, and steering-vector updates of residual writes.
//! Everything here is generated from `launch.toml`; the generated FFI calls
//! are the crate's only `unsafe`.

#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod generated {
    include!(concat!(env!("OUT_DIR"), "/launch.rs"));
}

pub use generated::*;

/// Largest rank a low-rank launch accepts (`kLowRankMaxRank`).
pub const LOW_RANK_MAX_RANK: u32 = 512;

/// Ranks the low-rank kernels reduce in one pass over an input row
/// (`kLowRankChunk`): small-row work above it needs scratch.
pub const LOW_RANK_CHUNK: u32 = 4;

/// Whether a pair of `inputs` and `rank` can take the matrix tile
/// (`TileShape`): registration and dispatch agree on it.
pub const fn tile_shape(inputs: u32, rank: u32) -> bool {
    rank > LOW_RANK_CHUNK && inputs != 0 && inputs.is_multiple_of(16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tile_takes_wide_ranks_at_multiples_of_sixteen() {
        assert!(!tile_shape(16, 4));
        assert!(tile_shape(16, 5));
        assert!(!tile_shape(12, 5));
        assert!(!tile_shape(0, 16));
        assert!(tile_shape(6144, 512));
    }
}
