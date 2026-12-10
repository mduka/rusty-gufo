//! The patch projections into the packed sequence and the video and audio
//! output heads after the last DiT block: the persistent weights
//! (`LoadHeads`) and the final AdaLN, F32 projection and bias of each head.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/denoiser.hip`
//! (`LoadHeads`, the heads of `ForwardDevice`).
//!
//! Owner: WP4 (denoiser).

use gufo_hip::{Bf16, DeviceBuffer, DeviceCopy, DeviceSlice, DeviceSliceMut, DeviceTensor, Stream};
use gufo_minimax_h3_kernels as kernels;

use super::gemm::F32Gemm;
use super::weights::{TensorSpec, require_tensors};
use super::{AUDIO_LATENT_CHANNELS, Setup, VIDEO_PATCH_WIDTH};
use crate::dit::{HIDDEN_SIZE, NORM_EPSILON};
use crate::runtime::{DType, Error, Result, hip_error};

/// `kFinalModulationSlots`: the final layer's shift and scale.
pub(super) const FINAL_MODULATION_SLOTS: usize = 2;

/// The persistent weights around the DiT core: the patch projections, the
/// final norm, the output heads and the final modulation table, frozen so
/// that the DiT workspace's stream reads them.
pub(super) struct Heads {
    pub(super) video_patch_weight: DeviceTensor<f32>,
    pub(super) video_patch_bias: DeviceTensor<f32>,
    pub(super) audio_patch_weight: DeviceTensor<f32>,
    pub(super) audio_patch_bias: DeviceTensor<f32>,
    pub(super) final_norm_weight: DeviceTensor<Bf16>,
    pub(super) final_video_weight: DeviceTensor<f32>,
    pub(super) final_video_bias: DeviceTensor<f32>,
    pub(super) final_audio_weight: DeviceTensor<f32>,
    pub(super) final_audio_bias: DeviceTensor<f32>,
    pub(super) final_modulation: DeviceTensor<Bf16>,
}

impl Heads {
    /// Device bytes of the weights and the final modulation.
    pub(super) fn bytes(&self) -> u64 {
        4 * (self.video_patch_weight.len()
            + self.video_patch_bias.len()
            + self.audio_patch_weight.len()
            + self.audio_patch_bias.len()
            + self.final_video_weight.len()
            + self.final_video_bias.len()
            + self.final_audio_weight.len()
            + self.final_audio_bias.len()) as u64
            + 2 * (self.final_norm_weight.len() + self.final_modulation.len()) as u64
    }
}

/// One output head (`ForwardDevice`'s tail for one modality): the final
/// AdaLN of its rows at `modulation_row` into `scratch` (F32), the F32
/// projection into `velocity` and its bias.
pub(super) struct HeadPass<'a> {
    pub(super) hidden: DeviceSlice<'a, Bf16>,
    pub(super) modulation_row: u32,
    pub(super) modulation_rows: usize,
    pub(super) rows: usize,
    pub(super) width: usize,
    pub(super) weight: DeviceSlice<'a, f32>,
    pub(super) bias: DeviceSlice<'a, f32>,
    pub(super) label: &'static str,
}

impl Heads {
    /// A patch projection into its rows of the trunk: the F32 GEMM of
    /// `input` (`rows · width`) into `scratch`, then the bias and the BF16
    /// cast into `output`.
    pub(super) fn patch_projection(
        stream: &Stream,
        gemm: &F32Gemm,
        [weight, bias]: [DeviceSlice<'_, f32>; 2],
        input: DeviceSlice<'_, f32>,
        scratch: &mut DeviceBuffer<f32>,
        (rows, width): (usize, usize),
        output: DeviceSliceMut<'_, Bf16>,
    ) -> Result<()> {
        let projected = rows * HIDDEN_SIZE;
        gemm.run(stream, weight, input, scratch.slice_mut(0..projected), rows, HIDDEN_SIZE, width)?;
        kernels::dit_add_bias_f32_to_bf16(
            stream,
            scratch.slice(0..projected),
            bias,
            output,
            rows as u32,
            HIDDEN_SIZE as u32,
        )
        .map_err(|error| hip_error("H3 patch projections", error))
    }

    pub(super) fn run_head(
        &self,
        stream: &Stream,
        gemm: &F32Gemm,
        pass: &HeadPass<'_>,
        mut scratch: DeviceSliceMut<'_, f32>,
        mut velocity: DeviceSliceMut<'_, f32>,
    ) -> Result<()> {
        kernels::dit_final_ada_ln(
            stream,
            pass.hidden,
            self.final_norm_weight.view(),
            self.final_modulation.view(),
            pass.modulation_row,
            scratch.reborrow(),
            pass.rows as u32,
            HIDDEN_SIZE as u32,
            FINAL_MODULATION_SLOTS as u32,
            0,
            1,
            NORM_EPSILON,
            pass.modulation_rows,
        )
        .map_err(|error| hip_error(pass.label, error))?;
        gemm.run(
            stream,
            pass.weight,
            scratch.as_const(),
            velocity.reborrow(),
            pass.rows,
            pass.width,
            HIDDEN_SIZE,
        )?;
        kernels::dit_add_bias_f32(stream, velocity, pass.bias, pass.rows as u32, pass.width as u32)
            .map_err(|error| hip_error("H3 final velocity heads", error))
    }
}

impl Setup<'_> {
    /// [`Setup::load`] into an immutable tensor, which every stream reads.
    fn load_frozen<T: DeviceCopy>(
        &mut self,
        descriptor: &crate::runtime::TensorDescriptor,
    ) -> Result<DeviceTensor<T>> {
        let buffer = self.load::<T>(descriptor)?;
        buffer.freeze(self.stream).map_err(|error| hip_error("copy MiniMax H3 tensor", error))
    }

    /// `LoadHeads`: the persistent head weights and the final modulation
    /// table on the device.
    pub(super) fn load_heads(&mut self, final_modulation_host: &[u16]) -> Result<Heads> {
        let [
            video_weight,
            video_bias,
            audio_weight,
            audio_bias,
            final_norm,
            final_video_weight,
            final_video_bias,
            final_audio_weight,
            final_audio_bias,
        ] = require_tensors(
            self.inventory,
            [
                TensorSpec::new(
                    "video_patch_proj.weight",
                    DType::Float32,
                    &[HIDDEN_SIZE, VIDEO_PATCH_WIDTH],
                ),
                TensorSpec::new("video_patch_proj.bias", DType::Float32, &[HIDDEN_SIZE]),
                TensorSpec::new(
                    "audio_patch_proj.weight",
                    DType::Float32,
                    &[HIDDEN_SIZE, AUDIO_LATENT_CHANNELS],
                ),
                TensorSpec::new("audio_patch_proj.bias", DType::Float32, &[HIDDEN_SIZE]),
                TensorSpec::new("final_layer.norm.weight", DType::BFloat16, &[HIDDEN_SIZE]),
                TensorSpec::new(
                    "final_layer.video_out.weight",
                    DType::Float32,
                    &[VIDEO_PATCH_WIDTH, HIDDEN_SIZE],
                ),
                TensorSpec::new("final_layer.video_out.bias", DType::Float32, &[VIDEO_PATCH_WIDTH]),
                TensorSpec::new(
                    "final_layer.audio_out.weight",
                    DType::Float32,
                    &[AUDIO_LATENT_CHANNELS, HIDDEN_SIZE],
                ),
                TensorSpec::new(
                    "final_layer.audio_out.bias",
                    DType::Float32,
                    &[AUDIO_LATENT_CHANNELS],
                ),
            ],
        )?;
        let video_patch_weight = self.load_frozen::<f32>(video_weight)?;
        let video_patch_bias = self.load_frozen::<f32>(video_bias)?;
        let audio_patch_weight = self.load_frozen::<f32>(audio_weight)?;
        let audio_patch_bias = self.load_frozen::<f32>(audio_bias)?;
        let final_norm_weight = self.load_frozen::<Bf16>(final_norm)?;
        let final_video_weight = self.load_frozen::<f32>(final_video_weight)?;
        let final_video_bias = self.load_frozen::<f32>(final_video_bias)?;
        let final_audio_weight = self.load_frozen::<f32>(final_audio_weight)?;
        let final_audio_bias = self.load_frozen::<f32>(final_audio_bias)?;
        let stream = self.stream;
        let mut final_modulation = stream
            .alloc_persistent::<Bf16>(final_modulation_host.len())
            .map_err(|error| hip_error("hipMalloc MiniMax H3 denoiser", error))?;
        let bits = final_modulation
            .as_mut_slice()
            .cast::<u16>()
            .ok_or_else(|| Error::runtime("copy H3 final modulation: BF16 is not 16-bit"))?;
        stream
            .upload(final_modulation_host, bits)
            .map_err(|error| hip_error("copy H3 final modulation", error))?;
        self.telemetry.cumulative_allocation_bytes += 2 * final_modulation.len() as u64;
        // Freezing synchronizes the stream (Gufo's "synchronize H3
        // persistent heads").
        let final_modulation = final_modulation
            .freeze(stream)
            .map_err(|error| hip_error("synchronize H3 persistent heads", error))?;
        Ok(Heads {
            video_patch_weight,
            video_patch_bias,
            audio_patch_weight,
            audio_patch_bias,
            final_norm_weight,
            final_video_weight,
            final_video_bias,
            final_audio_weight,
            final_audio_bias,
            final_modulation,
        })
    }
}
