//! The denoiser (`DenoiserSession`): the text refiner, RoPE tables, the time
//! embedding, the AdaLN precompute, gate scores and block thinning, the
//! heads, one forward pass over the 50 DiT blocks and the Euler loop with
//! reuse, whose update runs on the device (`sampling.hip`'s
//! `HipEulerUpdate`, the kernel crate's `euler_update`).
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/denoiser.cpp`,
//! `denoiser.hpp` and `denoiser.hip` (host code only).
//!
//! Owner: WP4 (denoiser); S1 adds the shared types and signatures.

mod blocks;
mod gemm;
mod heads;
mod modulation;
mod refiner;
mod rope;
mod session;
mod weights;

pub use modulation::{gate_score, select_gate_ranked_blocks};
pub use session::DenoiserSession;

use std::time::Instant;

use gufo_hip::{DeviceBuffer, DeviceCopy, PinnedBuffer, Stream};

use crate::runtime::{CancelCheck, Error, ModelInventory, Result, TensorDescriptor};
use crate::sampling::GenerationGeometry;

pub const TEXT_CONDITION_WIDTH: usize = 5120;
pub const VIDEO_LATENT_CHANNELS: usize = 24;
pub const VIDEO_PATCH_WIDTH: usize = 96;
pub const AUDIO_LATENT_CHANNELS: usize = 32;
pub const AUDIO_TRACKS: usize = 2;

/// `DenoiserOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenoiserOptions {
    pub geometry: GenerationGeometry,
    pub evaluations: i32,
    pub text_rows: usize,
    pub active_blocks: i32,
    pub reuse_interval: i32,
    pub row_parallel_attention: bool,
    /// Keyframe anchors as extra leading video rows; 0 keeps the text-only
    /// sequence `[text | audio | video]`.
    pub condition_video_rows: usize,
}

impl Default for DenoiserOptions {
    fn default() -> Self {
        Self {
            geometry: GenerationGeometry::default(),
            evaluations: 0,
            text_rows: 0,
            active_blocks: 50,
            reuse_interval: 1,
            row_parallel_attention: true,
            condition_video_rows: 0,
        }
    }
}

/// What the denoiser is conditioned on (`DenoiserConditioning`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DenoiserConditioning<'a> {
    /// The prompt encoder's layer 50, BF16 bits.
    pub layer50: &'a [u16],
    /// Its rows' modality tags (empty: all text).
    pub tags: &'a [u8],
    /// The anchors' patchified rows in packed order (first, then last),
    /// `condition_video_rows · VIDEO_PATCH_WIDTH` f32, frozen for the loop.
    pub condition_rows: &'a [f32],
    /// Each anchor's f64 rotary time, in the same order; empty for
    /// text-only requests.
    pub anchor_temporal: &'a [f64],
}

/// One forward pass's velocities (`DenoiserVelocity`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DenoiserVelocity {
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
}

/// `DenoiserTelemetry`.
#[derive(Debug, Clone, PartialEq)]
pub struct DenoiserTelemetry {
    pub setup_ms: f64,
    pub text_refiner_ms: f64,
    pub adaln_precompute_ms: f64,
    pub core_load_ms: f64,
    pub forward_ms: Vec<f64>,
    pub sampler_ms: f64,
    pub core_weight_bytes: u64,
    pub persistent_bytes: u64,
    pub scratch_bytes: u64,
    pub peak_live_bytes: u64,
    pub cumulative_allocation_bytes: u64,
    pub core_gemm_plan_validations: u64,
    pub minor_page_faults: u64,
    pub major_page_faults: u64,
    pub swap_bytes: u64,
    pub dispatches: u64,
    pub scratch_address: usize,
    pub row_parallel_attention: bool,
    pub first_non_finite: String,
}

impl Default for DenoiserTelemetry {
    fn default() -> Self {
        Self {
            setup_ms: 0.0,
            text_refiner_ms: 0.0,
            adaln_precompute_ms: 0.0,
            core_load_ms: 0.0,
            forward_ms: Vec::new(),
            sampler_ms: 0.0,
            core_weight_bytes: 0,
            persistent_bytes: 0,
            scratch_bytes: 0,
            peak_live_bytes: 0,
            cumulative_allocation_bytes: 0,
            core_gemm_plan_validations: 0,
            minor_page_faults: 0,
            major_page_faults: 0,
            swap_bytes: 0,
            dispatches: 0,
            scratch_address: 0,
            row_parallel_attention: true,
            first_non_finite: String::new(),
        }
    }
}

/// Receives the completed and total Euler steps (`DenoiserProgress`).
pub type DenoiserProgress<'a> = &'a mut dyn FnMut(i32, i32);

/// `Milliseconds(begin, Clock::now())`.
fn milliseconds(begin: Instant) -> f64 {
    begin.elapsed().as_secs_f64() * 1000.0
}

/// What session creation works with (the creation half of Gufo's `Impl`):
/// the inventory, the stream, the weight staging buffer and the BF16 GEMM of
/// the text refiner and the AdaLN projections, which creation releases.
struct Setup<'a> {
    inventory: &'a ModelInventory,
    stream: &'a Stream,
    staging: PinnedBuffer<u8>,
    gemm: Option<gemm::Bf16Gemm>,
    cancel: CancelCheck<'a>,
    row_parallel_attention: bool,
    telemetry: DenoiserTelemetry,
}

impl Setup<'_> {
    /// `Impl::Load`: a tensor on the device, counted as allocated.
    fn load<T: DeviceCopy>(&mut self, descriptor: &TensorDescriptor) -> Result<DeviceBuffer<T>> {
        let buffer = weights::load_tensor(
            self.inventory,
            descriptor,
            self.stream,
            &mut self.staging,
            self.cancel,
        )?;
        self.telemetry.cumulative_allocation_bytes += descriptor.payload_bytes;
        Ok(buffer)
    }

    fn gemm(&mut self) -> Result<&mut gemm::Bf16Gemm> {
        self.gemm
            .as_mut()
            .ok_or_else(|| Error::runtime("MiniMax H3 BF16 GEMM plan is not selected"))
    }
}
