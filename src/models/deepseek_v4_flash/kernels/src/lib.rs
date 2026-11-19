//! DeepSeek V4 Flash kernels and their routing.
//!
//! The kernels and their launchers are one HIP translation unit
//! (`kernels/rocm/backend.hip.cpp`); the launchers of `launch.toml` are
//! called through the generated wrappers, which check every extent and
//! index contract before a launch. [`Backend`] owns the device state the
//! C++ runtime kept in globals (the stream, the BLAS handles, the resident
//! weights, the scratch and the F16 weight cache), and the op modules route
//! each operation to its launchers as the C++ launchers chose.

#![deny(unsafe_code)]

mod backend;
mod ops;
mod tensor;

#[allow(unsafe_code)]
mod generated {
    include!(concat!(env!("OUT_DIR"), "/launch.rs"));
}

/// Loads the kernels' code objects ahead of their first launch.
pub use generated::load_code_objects;
/// The extent probes of the generated launchers (`tests/extents.rs`).
pub use generated::probes;

pub use backend::{Backend, BatchMode, Error, F16_ROW_PAD, F16Rows, Model, Result, SnapshotReader};
pub use ops::{
    CANDIDATES_BYTES, CompressorStep, CompressorWeights, ExpertSelection, F16WeightCopy, HashTable,
    N_EXPERT, N_EXPERT_USED, Rope, RoutedExperts, RoutedMoe, Weight, q8_0_act_bytes,
    q8_k_act_bytes,
};
pub use tensor::{DeviceTensor, Input, Output, Tensor, TensorView, TensorViewMut, VIEW_ALIGNMENT};
