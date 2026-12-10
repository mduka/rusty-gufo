//! MiniMax H3 kernels (Gufo v0.40.0's `src/models/minimax_h3` device code).
//! The launchers are generated from `launch.toml`; the generated FFI calls
//! are the crate's only `unsafe`.

#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod generated {
    include!(concat!(env!("OUT_DIR"), "/launch.rs"));
}

pub use generated::*;
