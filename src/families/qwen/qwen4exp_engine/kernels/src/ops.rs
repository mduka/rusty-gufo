//! The `qwen4exp` per-launch operator table (`Qwen4expOps`, Gufo #1628's
//! `src/families/qwen/qwen4exp_kernels/qwen4exp_ops.hpp`). Each entry is a
//! launcher of a model's kernel crate, which instantiates the family's
//! header-only kernels at the model's own `Geometry`
//! (`src/models/<model>/kernels/rocm/model_ops.hip.cpp`, `DefaultOps<G>()`)
//! and may replace one with a kernel tuned for its shape. The engine calls an
//! entry through the table, so it changes which kernel a launch runs, never
//! when it runs: pass structure, fusion decisions and graph capture stay in
//! the engine. An entry costs one indirect call per launch.

use gufo_hip::{DeviceSlice, DeviceSliceMut, HipError, Launch, LaunchError, QuantSlice, Stream};

/// `hc_mix_q8_fused` (`HcMixQ8Fused`, `hc_mix_fused.hip.hpp`): a decode
/// batch's combine, down projection, SiLU scale, up projection and mixer
/// epilogue in one launch; unsupported, with nothing launched, for operands
/// it does not take (another geometry than the model's). The combine steers
/// `block_out`'s row by the given term (`HcFusedMix::steer`, Gufo #2070).
pub type HcMixQ8Fused = fn(
    &Stream,
    QuantSlice<'_>,
    QuantSlice<'_>,
    DeviceSliceMut<'_, f32>,
    DeviceSlice<'_, f32>,
    DeviceSliceMut<'_, f32>,
    u32,
    DeviceSlice<'_, f32>,
    DeviceSliceMut<'_, f32>,
    DeviceSliceMut<'_, u8>,
    DeviceSliceMut<'_, f32>,
    DeviceSliceMut<'_, u8>,
    u32,
    Option<DeviceSlice<'_, f32>>,
    DeviceSliceMut<'_, f32>,
    Option<DeviceSliceMut<'_, u8>>,
    u32,
    u32,
    u32,
    f32,
    f32,
    Option<DeviceSlice<'_, u8>>,
    usize,
    DeviceSliceMut<'_, u32>,
    usize,
    u32,
    Option<DeviceSlice<'_, f32>>,
    f32,
    bool,
    usize,
) -> Result<Launch, LaunchError>;

/// `hc_mix_q8_fused_moe`: [`HcMixQ8Fused`] that first runs the MoE epilogue
/// into `block_out` (`HcFusedMix::moe_out`).
pub type HcMixQ8FusedMoe = fn(
    &Stream,
    QuantSlice<'_>,
    QuantSlice<'_>,
    DeviceSliceMut<'_, f32>,
    DeviceSliceMut<'_, f32>,
    DeviceSliceMut<'_, f32>,
    u32,
    DeviceSlice<'_, f32>,
    DeviceSliceMut<'_, f32>,
    DeviceSliceMut<'_, u8>,
    DeviceSliceMut<'_, f32>,
    DeviceSliceMut<'_, u8>,
    u32,
    Option<DeviceSlice<'_, f32>>,
    DeviceSliceMut<'_, f32>,
    Option<DeviceSliceMut<'_, u8>>,
    u32,
    u32,
    u32,
    f32,
    f32,
    Option<DeviceSlice<'_, u8>>,
    usize,
    DeviceSlice<'_, f32>,
    DeviceSlice<'_, f32>,
    DeviceSlice<'_, f32>,
    DeviceSlice<'_, f32>,
    u32,
    u32,
    DeviceSliceMut<'_, u32>,
    usize,
    u32,
    Option<DeviceSlice<'_, f32>>,
    f32,
    bool,
    usize,
) -> Result<Launch, LaunchError>;

/// A model's operator table (`Qwen4expOps`).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4expOps {
    /// Loads the code objects of the model's kernel crate before their
    /// first launch (its generated `load_code_objects`).
    pub load_code_objects: fn() -> Result<(), HipError>,
    /// `hc_mix_q8_fused` at the model's geometry.
    pub hc_mix_q8_fused: HcMixQ8Fused,
    /// `hc_mix_q8_fused_moe` at the model's geometry.
    pub hc_mix_q8_fused_moe: HcMixQ8FusedMoe,
    /// `u32` words of the fused mixer's state, allocated zeroed once
    /// (`hc_mix_q8_fused_state_bytes() / 4`).
    pub hc_mix_q8_fused_state_words: usize,
}
