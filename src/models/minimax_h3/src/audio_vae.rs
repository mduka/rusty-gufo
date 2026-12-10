//! The AudioVAE decoder: audio latents to 32 kHz stereo F32 PCM over F32
//! rocBLAS GEMMs.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/audio_vae.cpp`,
//! `audio_vae.hpp` and `audio_vae.hip` (host code only); its kernels
//! (`audio_vae_ops.hip.hpp`) are the kernel crate's.
//!
//! The decoder reads its F32 tensors straight from the shards through a
//! 16 MiB page-locked staging buffer (not through a phase session), folds
//! each weight-normalized convolution on the device, and runs every
//! convolution as an im2col launch, one F32 rocBLAS GEMM (standard
//! algorithm, atomics not allowed) and a bias launch, in Gufo's order and
//! with Gufo's five rotating scratch buffers.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::time::Instant;

use gufo_hip::blas::{GemmProblem, Op, RocBlas, RocblasAlgo};
use gufo_hip::{DeviceBuffer, DeviceSlice, DeviceSliceMut, HostMemory, Stream};
use gufo_json::{Limits, Value};
use gufo_minimax_h3_kernels as k;

use crate::residency::ProcessFaults;
use crate::runtime::{
    CancelCheck, DType, Error, ModelInventory, Result, TensorDescriptor, hip_error,
};

pub const LATENT_CHANNELS: i32 = 32;
pub const STEREO_CHANNELS: i32 = 2;
pub const SAMPLE_RATE: i32 = 32_000;
pub const HOP_LENGTH: i32 = 800;

/// Decoded audio (`AudioWaveform`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudioWaveform {
    pub channels: i32,
    pub samples: i32,
    pub sample_rate: i32,
    /// Channel-major f32 PCM: `[channels][samples]`.
    pub pcm: Vec<f32>,
}

/// `AudioVaeTelemetry`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudioVaeTelemetry {
    pub load_ms: f64,
    pub stage_ms: Vec<f64>,
    pub decode_ms: f64,
    pub weight_bytes: u64,
    pub persistent_bytes: u64,
    pub scratch_bytes: u64,
    pub peak_live_bytes: u64,
    pub cumulative_allocation_bytes: u64,
    pub minor_page_faults: u64,
    pub major_page_faults: u64,
    pub swap_bytes: u64,
    pub dispatches: u64,
    pub scratch_address: usize,
    pub first_non_finite: String,
}

/// Receives the completed and total stages (`AudioVaeProgress`).
pub type AudioVaeProgress<'a> = &'a mut dyn FnMut(i32, i32);

const WEIGHT_STAGING_BYTES: usize = 16 << 20;
const LATENT_DIMENSION: u32 = 2048;
const DECODER_DIMENSION: u32 = 1024;
const STAGES: usize = 7;
const RESIDUAL_BLOCKS: usize = 3;
const RESIDUAL_PAIRS: usize = 3;
const FILTER_SIZE: u64 = 12;
const UPSAMPLE_RATES: [u32; STAGES] = [5, 5, 2, 2, 2, 2, 2];
const UPSAMPLE_KERNELS: [u32; STAGES] = [9, 9, 4, 4, 4, 4, 4];
const RESIDUAL_KERNELS: [u32; RESIDUAL_BLOCKS] = [3, 7, 11];
const RESIDUAL_DILATIONS: [u32; RESIDUAL_PAIRS] = [1, 3, 5];
const STEREO: u32 = STEREO_CHANNELS as u32;
const SCRATCH_BUFFERS: usize = 5;

fn milliseconds(begin: Instant) -> f64 {
    begin.elapsed().as_secs_f64() * 1000.0
}

/// `ValidateTarget`: an integrated gfx1151.
fn validate_target() -> Result<()> {
    let properties =
        gufo_hip::device_properties(0).map_err(|e| hip_error("hipGetDeviceProperties", e))?;
    if !properties.arch_name.starts_with("gfx1151") || !properties.integrated {
        return Err(Error::runtime(format!(
            "MiniMax H3 AudioVAE supports only integrated gfx1151 Gufo Halo; detected {}",
            properties.arch_name
        )));
    }
    Ok(())
}

/// One convolution (`ConvWeights`): `[out][in][kernel]`, or for a
/// transposed one `[in][out][kernel]` folded to `[out][in][kernel]`.
struct ConvWeights {
    weight: DeviceBuffer<f32>,
    bias: Option<DeviceBuffer<f32>>,
    input_channels: u32,
    output_channels: u32,
    kernel: u32,
    padding: u32,
    dilation: u32,
    stride: u32,
    transpose: bool,
}

/// A SnakeBeta activation's logarithmic `alpha` and `beta`.
struct ActivationWeights {
    alpha: DeviceBuffer<f32>,
    beta: DeviceBuffer<f32>,
}

struct ResidualWeights {
    /// `RESIDUAL_PAIRS * 2`.
    activations: Vec<ActivationWeights>,
    conv1: Vec<ConvWeights>,
    conv2: Vec<ConvWeights>,
}

struct StageWeights {
    upsample: ConvWeights,
    residuals: Vec<ResidualWeights>,
}

struct Weights {
    upsample_filter: DeviceBuffer<f32>,
    downsample_filter: DeviceBuffer<f32>,
    input_projection: ConvWeights,
    pre: ConvWeights,
    stages: Vec<StageWeights>,
    post_activation: ActivationWeights,
    post: ConvWeights,
}

/// The runtime buffers of `AllocateRuntime`.
struct Buffers {
    latent_mean: DeviceBuffer<f32>,
    latent_std: DeviceBuffer<f32>,
    normalized_latent: DeviceBuffer<f32>,
    latent_rows: DeviceBuffer<f32>,
    scratch: [DeviceBuffer<f32>; SCRATCH_BUFFERS],
    convolution_columns: DeviceBuffer<f32>,
    activation_upsampled: DeviceBuffer<f32>,
    channel_major_output: DeviceBuffer<f32>,
    convolution_column_elements: usize,
}

fn allocate(stream: &Stream, elements: usize) -> Result<DeviceBuffer<f32>> {
    stream
        .alloc_persistent::<f32>(elements)
        .map_err(|e| hip_error("hipMalloc MiniMax H3 AudioVAE", e))
}

fn bytes(buffer: &DeviceBuffer<f32>) -> u64 {
    (buffer.len() * size_of::<f32>()) as u64
}

/// `RequireTensor`.
fn require_tensor<'i>(
    inventory: &'i ModelInventory,
    name: &str,
    shape: &[u64],
) -> Result<&'i TensorDescriptor> {
    let descriptor = inventory
        .find_tensor(name)
        .ok_or_else(|| Error::runtime(format!("MiniMax H3 AudioVAE tensor is missing: {name}")))?;
    if descriptor.dtype != DType::Float32 || descriptor.shape != shape {
        return Err(Error::runtime(format!("MiniMax H3 AudioVAE tensor contract differs: {name}")));
    }
    Ok(descriptor)
}

/// The weight loads of `Create`: tensors read through the staging buffer.
struct Loader<'a> {
    inventory: &'a ModelInventory,
    stream: &'a Stream,
    staging: &'a mut HostMemory,
    cancel: CancelCheck<'a>,
    telemetry: &'a mut AudioVaeTelemetry,
}

impl Loader<'_> {
    /// `LoadTensor`: the payload in staging-sized pieces, each read, copied
    /// and synchronized before the next.
    fn load_tensor(&mut self, descriptor: &TensorDescriptor) -> Result<DeviceBuffer<f32>> {
        let total = usize::try_from(descriptor.payload_bytes)
            .map_err(|_| Error::runtime("hipMalloc MiniMax H3 AudioVAE: tensor too large"))?;
        let mut output = allocate(self.stream, total / size_of::<f32>())?;
        let path = self.inventory.model_root().join(&descriptor.shard);
        let file = File::open(&path).map_err(|e| {
            Error::runtime(format!("cannot open MiniMax H3 AudioVAE shard {}: {e}", path.display()))
        })?;
        let staging_bytes = self.staging.len();
        let mut copied = 0usize;
        while copied < total {
            if self.cancel.is_cancelled() {
                return Err(Error::runtime("MiniMax H3 AudioVAE weight load cancelled"));
            }
            let chunk = staging_bytes.min(total - copied);
            let staging = &mut self.staging.as_mut_slice()[..chunk];
            let mut read = 0usize;
            while read < chunk {
                match file
                    .read_at(&mut staging[read..], descriptor.file_offset + (copied + read) as u64)
                {
                    Ok(0) | Err(_) => {
                        return Err(Error::runtime(format!(
                            "short read loading MiniMax H3 AudioVAE tensor {}",
                            descriptor.name
                        )));
                    }
                    Ok(count) => read += count,
                }
            }
            let range = copied / size_of::<f32>()..(copied + chunk) / size_of::<f32>();
            self.stream
                .upload_bytes(&self.staging.as_slice()[..chunk], output.slice_mut(range))
                .map_err(|e| hip_error("copy MiniMax H3 AudioVAE tensor", e))?;
            copied += chunk;
        }
        Ok(output)
    }

    /// `Load`.
    fn load(&mut self, descriptor: &TensorDescriptor, resident: bool) -> Result<DeviceBuffer<f32>> {
        let output = self.load_tensor(descriptor)?;
        self.telemetry.cumulative_allocation_bytes += descriptor.payload_bytes;
        if resident {
            self.telemetry.weight_bytes += descriptor.payload_bytes;
        }
        Ok(output)
    }

    /// `LoadNamed`.
    fn load_named(
        &mut self,
        name: &str,
        shape: &[u64],
        resident: bool,
    ) -> Result<DeviceBuffer<f32>> {
        let descriptor = require_tensor(self.inventory, name, shape)?;
        self.load(descriptor, resident)
    }

    /// `LoadActivation`.
    fn load_activation(&mut self, prefix: &str, channels: u32) -> Result<ActivationWeights> {
        let channels = u64::from(channels);
        let alpha = self.load_named(&format!("{prefix}.act.alpha"), &[channels], true)?;
        let beta = self.load_named(&format!("{prefix}.act.beta"), &[channels], true)?;
        Ok(ActivationWeights { alpha, beta })
    }

    /// `LoadPlainConv`.
    #[allow(clippy::too_many_arguments)]
    fn load_plain_conv(
        &mut self,
        prefix: &str,
        input_channels: u32,
        output_channels: u32,
        kernel: u32,
        padding: u32,
        dilation: u32,
        has_bias: bool,
    ) -> Result<ConvWeights> {
        let weight = self.load_named(
            &format!("{prefix}.weight"),
            &[u64::from(output_channels), u64::from(input_channels), u64::from(kernel)],
            true,
        )?;
        let bias = if has_bias {
            Some(self.load_named(&format!("{prefix}.bias"), &[u64::from(output_channels)], true)?)
        } else {
            None
        };
        Ok(ConvWeights {
            weight,
            bias,
            input_channels,
            output_channels,
            kernel,
            padding,
            dilation,
            stride: 1,
            transpose: false,
        })
    }

    /// `LoadNormalizedConv`: `weight_g · weight_v / |weight_v|` per outer
    /// row, folded on the device; `weight_v` and `weight_g` are freed once
    /// the convolution is loaded.
    #[allow(clippy::too_many_arguments)]
    fn load_normalized_conv(
        &mut self,
        prefix: &str,
        input_channels: u32,
        output_channels: u32,
        kernel: u32,
        padding: u32,
        dilation: u32,
        stride: u32,
        transpose: bool,
        has_bias: bool,
    ) -> Result<ConvWeights> {
        let outer = if transpose { input_channels } else { output_channels };
        let inner_channels = if transpose { output_channels } else { input_channels };
        let vector = self.load_named(
            &format!("{prefix}.weight_v"),
            &[u64::from(outer), u64::from(inner_channels), u64::from(kernel)],
            false,
        )?;
        let magnitude =
            self.load_named(&format!("{prefix}.weight_g"), &[u64::from(outer), 1, 1], false)?;
        let mut weight = allocate(self.stream, vector.len())?;
        self.telemetry.cumulative_allocation_bytes += bytes(&vector);
        let launched = if transpose {
            k::audio_vae_weight_norm_transpose(
                self.stream,
                vector.as_slice(),
                magnitude.as_slice(),
                weight.as_mut_slice(),
                input_channels,
                output_channels,
                kernel,
            )
        } else {
            k::audio_vae_weight_norm(
                self.stream,
                vector.as_slice(),
                magnitude.as_slice(),
                weight.as_mut_slice(),
                outer,
                inner_channels * kernel,
            )
        };
        launched.map_err(|e| hip_error("normalize MiniMax H3 AudioVAE convolution", e))?;
        self.stream
            .synchronize()
            .map_err(|e| hip_error("synchronize MiniMax H3 AudioVAE weight norm", e))?;
        self.telemetry.weight_bytes += bytes(&weight);
        let bias = if has_bias {
            Some(self.load_named(&format!("{prefix}.bias"), &[u64::from(output_channels)], true)?)
        } else {
            None
        };
        drop((vector, magnitude));
        Ok(ConvWeights {
            weight,
            bias,
            input_channels,
            output_channels,
            kernel,
            padding,
            dilation,
            stride,
            transpose,
        })
    }

    /// `LoadWeights`.
    fn load_weights(&mut self) -> Result<Weights> {
        let begin = Instant::now();
        let upsample_filter =
            self.load_named("decoder.activation_post.upsample.filter", &[1, 1, FILTER_SIZE], true)?;
        let downsample_filter = self.load_named(
            "decoder.activation_post.downsample.lowpass.filter",
            &[1, 1, FILTER_SIZE],
            true,
        )?;
        let input_projection = self.load_plain_conv(
            "dec_in_proj",
            LATENT_CHANNELS as u32,
            LATENT_DIMENSION,
            1,
            0,
            1,
            true,
        )?;
        let pre = self.load_normalized_conv(
            "decoder.conv_pre",
            LATENT_DIMENSION,
            DECODER_DIMENSION,
            7,
            3,
            1,
            1,
            false,
            true,
        )?;
        let mut stages = Vec::with_capacity(STAGES);
        for stage in 0..STAGES {
            if self.cancel.is_cancelled() {
                return Err(Error::runtime(format!(
                    "MiniMax H3 AudioVAE load cancelled before stage {stage}"
                )));
            }
            let input_channels = DECODER_DIMENSION >> stage;
            let output_channels = DECODER_DIMENSION >> (stage + 1);
            let kernel = UPSAMPLE_KERNELS[stage];
            let stride = UPSAMPLE_RATES[stage];
            let padding = (kernel - stride) / 2;
            let upsample = self.load_normalized_conv(
                &format!("decoder.ups.{stage}.0"),
                input_channels,
                output_channels,
                kernel,
                padding,
                1,
                stride,
                true,
                true,
            )?;
            let mut residuals = Vec::with_capacity(RESIDUAL_BLOCKS);
            for (block, &residual_kernel) in RESIDUAL_KERNELS.iter().enumerate() {
                let global = stage * RESIDUAL_BLOCKS + block;
                let mut residual = ResidualWeights {
                    activations: Vec::with_capacity(RESIDUAL_PAIRS * 2),
                    conv1: Vec::with_capacity(RESIDUAL_PAIRS),
                    conv2: Vec::with_capacity(RESIDUAL_PAIRS),
                };
                for (pair, &dilation) in RESIDUAL_DILATIONS.iter().enumerate() {
                    for which in 0..2 {
                        let activation = pair * 2 + which;
                        residual.activations.push(self.load_activation(
                            &format!("decoder.resblocks.{global}.activations.{activation}"),
                            output_channels,
                        )?);
                    }
                    let dilated_padding = dilation * (residual_kernel - 1) / 2;
                    residual.conv1.push(self.load_normalized_conv(
                        &format!("decoder.resblocks.{global}.convs1.{pair}"),
                        output_channels,
                        output_channels,
                        residual_kernel,
                        dilated_padding,
                        dilation,
                        1,
                        false,
                        true,
                    )?);
                    residual.conv2.push(self.load_normalized_conv(
                        &format!("decoder.resblocks.{global}.convs2.{pair}"),
                        output_channels,
                        output_channels,
                        residual_kernel,
                        (residual_kernel - 1) / 2,
                        1,
                        1,
                        false,
                        true,
                    )?);
                }
                residuals.push(residual);
            }
            stages.push(StageWeights { upsample, residuals });
        }
        let post_activation = self.load_activation("decoder.activation_post", 8)?;
        let post =
            self.load_normalized_conv("decoder.conv_post", 8, 1, 7, 3, 1, 1, false, false)?;
        self.telemetry.load_ms = milliseconds(begin);
        Ok(Weights {
            upsample_filter,
            downsample_filter,
            input_projection,
            pre,
            stages,
            post_activation,
            post,
        })
    }
}

/// `ReadLatentNormalization`: `latents_mean` and `latents_std` of
/// `FL2VA/audio_vae/config.json`.
#[allow(clippy::type_complexity)]
fn read_latent_normalization(
    inventory: &ModelInventory,
) -> Result<([f32; LATENT_CHANNELS as usize], [f32; LATENT_CHANNELS as usize])> {
    let fail =
        |reason: &str| Error::runtime(format!("MiniMax H3 AudioVAE config failed: {reason}"));
    let path = inventory.model_root().join("FL2VA/audio_vae/config.json");
    let text =
        std::fs::read(&path).map_err(|e| fail(&format!("cannot read {}: {e}", path.display())))?;
    let config = gufo_json::parse_value(&text, Limits { bytes: 1 << 20, values: usize::MAX })
        .map_err(|e| fail(&format!("{e:?}")))?;
    let array = |key: &str| config.get(key).and_then(Value::as_array);
    let (Some(mean_value), Some(std_value)) = (array("latents_mean"), array("latents_std")) else {
        return Err(fail("latent normalization shape differs"));
    };
    let mut mean = [0.0f32; LATENT_CHANNELS as usize];
    let mut deviation = [0.0f32; LATENT_CHANNELS as usize];
    if mean_value.len() != mean.len() || std_value.len() != deviation.len() {
        return Err(fail("latent normalization shape differs"));
    }
    let number = |value: &Value| {
        value.as_number().map(|number| number.value()).ok_or_else(|| fail("expected a number"))
    };
    for index in 0..mean.len() {
        mean[index] = number(&mean_value[index])? as f32;
        deviation[index] = number(&std_value[index])? as f32;
        if !mean[index].is_finite() || !deviation[index].is_finite() || deviation[index] <= 0.0 {
            return Err(fail("latent normalization contains invalid values"));
        }
    }
    Ok((mean, deviation))
}

/// `AllocateRuntime`: buffers for the largest convolution and activation of
/// the latent length, the normalization constants and the telemetry's
/// memory figures.
fn allocate_runtime(
    stream: &Stream,
    latent_length: i32,
    sample_count: i32,
    mean: &[f32; LATENT_CHANNELS as usize],
    deviation: &[f32; LATENT_CHANNELS as usize],
    telemetry: &mut AudioVaeTelemetry,
) -> Result<Buffers> {
    let mut length = latent_length as u64;
    let mut convolution_column_elements = 0usize;
    let mut add_column_shape = |output_length: u64, input_channels: u64, kernel: u64| {
        let elements = u64::from(STEREO) * output_length * input_channels * kernel;
        if let Ok(elements) = usize::try_from(elements) {
            convolution_column_elements = convolution_column_elements.max(elements);
        }
    };
    add_column_shape(length, LATENT_CHANNELS as u64, 1);
    add_column_shape(length, u64::from(LATENT_DIMENSION), 7);
    let mut scratch_elements = STEREO as usize * latent_length as usize * LATENT_DIMENSION as usize;
    let mut channels = DECODER_DIMENSION;
    for stage in 0..STAGES {
        let input_channels = channels;
        length *= u64::from(UPSAMPLE_RATES[stage]);
        channels >>= 1;
        add_column_shape(length, u64::from(input_channels), u64::from(UPSAMPLE_KERNELS[stage]));
        for kernel in RESIDUAL_KERNELS {
            add_column_shape(length, u64::from(channels), u64::from(kernel));
        }
        let elements = u64::from(STEREO) * length * u64::from(channels);
        let Ok(elements) = usize::try_from(elements) else {
            return Err(Error::runtime("MiniMax H3 AudioVAE scratch size overflows"));
        };
        scratch_elements = scratch_elements.max(elements);
    }
    add_column_shape(length, 8, 7);
    if convolution_column_elements == 0 {
        return Err(Error::runtime("MiniMax H3 AudioVAE convolution workspace overflows"));
    }
    let latent_elements = LATENT_CHANNELS as usize * STEREO as usize * latent_length as usize;
    let row_elements = STEREO as usize * latent_length as usize * LATENT_CHANNELS as usize;
    let mut latent_mean = allocate(stream, mean.len())?;
    let mut latent_std = allocate(stream, deviation.len())?;
    let normalized_latent = allocate(stream, latent_elements)?;
    let latent_rows = allocate(stream, row_elements)?;
    let convolution_columns = allocate(stream, convolution_column_elements)?;
    let activation_upsampled = allocate(stream, scratch_elements * 2)?;
    let channel_major_output = allocate(stream, STEREO as usize * sample_count as usize)?;
    let scratch = [
        allocate(stream, scratch_elements)?,
        allocate(stream, scratch_elements)?,
        allocate(stream, scratch_elements)?,
        allocate(stream, scratch_elements)?,
        allocate(stream, scratch_elements)?,
    ];
    stream
        .upload(mean, latent_mean.as_mut_slice())
        .map_err(|e| hip_error("copy H3 AudioVAE latent mean", e))?;
    stream
        .upload(deviation, latent_std.as_mut_slice())
        .map_err(|e| hip_error("copy H3 AudioVAE latent deviation", e))?;
    stream.synchronize().map_err(|e| hip_error("synchronize H3 AudioVAE setup", e))?;
    let runtime_bytes = bytes(&latent_mean)
        + bytes(&latent_std)
        + bytes(&normalized_latent)
        + bytes(&latent_rows)
        + bytes(&convolution_columns)
        + bytes(&activation_upsampled)
        + bytes(&channel_major_output)
        + scratch.len() as u64 * bytes(&scratch[0]);
    telemetry.persistent_bytes = telemetry.weight_bytes
        + bytes(&latent_mean)
        + bytes(&latent_std)
        + bytes(&normalized_latent);
    telemetry.scratch_bytes =
        runtime_bytes - bytes(&latent_mean) - bytes(&latent_std) - bytes(&normalized_latent);
    telemetry.peak_live_bytes = telemetry.persistent_bytes + telemetry.scratch_bytes;
    telemetry.cumulative_allocation_bytes += runtime_bytes;
    telemetry.scratch_address = scratch[0].as_slice().address();
    telemetry.swap_bytes = ProcessFaults::now().swap_bytes;
    Ok(Buffers {
        latent_mean,
        latent_std,
        normalized_latent,
        latent_rows,
        scratch,
        convolution_columns,
        activation_upsampled,
        channel_major_output,
        convolution_column_elements,
    })
}

/// The convolution and activation steps of `Execute` (`RunConv`,
/// `RunActivation`) over the shared workspaces.
struct Steps<'a> {
    stream: &'a Stream,
    gemm: Option<&'a RocBlas>,
    columns: &'a mut DeviceBuffer<f32>,
    column_elements: usize,
    activation_upsampled: &'a mut DeviceBuffer<f32>,
    upsample_filter: &'a DeviceBuffer<f32>,
    downsample_filter: &'a DeviceBuffer<f32>,
    dispatches: &'a mut u64,
}

impl Steps<'_> {
    /// `F32ConvGemm::Run`: `output[rows][output_channels] = columns[rows]
    /// [reduction] · weight[output_channels][reduction]ᵀ`.
    fn gemm(
        &mut self,
        weight: DeviceSlice<'_, f32>,
        output: DeviceSliceMut<'_, f32>,
        batch_rows: usize,
        output_channels: usize,
        reduction: usize,
    ) -> Result<()> {
        let maximum = i32::MAX as usize;
        let Some(gemm) = self.gemm else {
            return Err(Error::runtime("invalid MiniMax H3 AudioVAE F32 convolution GEMM"));
        };
        if batch_rows == 0
            || output_channels == 0
            || reduction == 0
            || batch_rows > maximum
            || output_channels > maximum
            || reduction > maximum
        {
            return Err(Error::runtime("invalid MiniMax H3 AudioVAE F32 convolution GEMM"));
        }
        let problem = GemmProblem {
            trans_a: Op::T,
            trans_b: Op::N,
            m: output_channels,
            n: batch_rows,
            k: reduction,
        };
        gemm.gemm_ex(
            self.stream,
            problem,
            weight,
            reduction,
            self.columns.as_slice(),
            reduction,
            None,
            output,
            output_channels,
            RocblasAlgo::Standard,
        )
        .map_err(|e| hip_error("invalid MiniMax H3 AudioVAE F32 convolution GEMM", e))?
        .map_err(|status| {
            Error::runtime(format!(
                "MiniMax H3 AudioVAE F32 convolution GEMM failed: {}",
                status.code
            ))
        })
    }

    /// `RunConv`.
    fn conv(
        &mut self,
        conv: &ConvWeights,
        input: DeviceSlice<'_, f32>,
        mut output: DeviceSliceMut<'_, f32>,
        input_length: u32,
        output_length: u32,
    ) -> Result<()> {
        let rows = STEREO as usize * output_length as usize;
        let reduction = conv.input_channels as usize * conv.kernel as usize;
        if rows > usize::MAX / reduction || rows * reduction > self.column_elements {
            return Err(Error::runtime("MiniMax H3 AudioVAE convolution workspace is too small"));
        }
        let launched = if conv.transpose {
            k::audio_vae_conv_transpose1d_im2col(
                self.stream,
                input,
                self.columns.as_mut_slice(),
                STEREO,
                input_length,
                conv.input_channels,
                output_length,
                conv.kernel,
                conv.stride,
                conv.padding,
            )
        } else {
            k::audio_vae_conv1d_im2col(
                self.stream,
                input,
                self.columns.as_mut_slice(),
                STEREO,
                input_length,
                conv.input_channels,
                output_length,
                conv.kernel,
                conv.padding,
                conv.dilation,
            )
        };
        *self.dispatches += 1;
        launched.map_err(|e| {
            hip_error(
                if conv.transpose { "H3 AudioVAE transposed im2col" } else { "H3 AudioVAE im2col" },
                e,
            )
        })?;
        self.gemm(
            conv.weight.as_slice(),
            output.reborrow(),
            rows,
            conv.output_channels as usize,
            reduction,
        )?;
        *self.dispatches += 1;
        if let Some(bias) = &conv.bias {
            let launched = k::audio_vae_add_conv_bias(
                self.stream,
                output,
                bias.as_slice(),
                rows,
                conv.output_channels,
            );
            *self.dispatches += 1;
            launched.map_err(|e| hip_error("H3 AudioVAE convolution bias", e))?;
        }
        Ok(())
    }

    /// `RunActivation`: the alias-free SnakeBeta, upsampled into the
    /// activation workspace and filtered back down.
    fn activation(
        &mut self,
        activation: &ActivationWeights,
        input: DeviceSlice<'_, f32>,
        output: DeviceSliceMut<'_, f32>,
        length: u32,
        channels: u32,
    ) -> Result<()> {
        let elements = STEREO as usize * length as usize * channels as usize;
        if elements > self.activation_upsampled.len() / 2 {
            return Err(Error::runtime("MiniMax H3 AudioVAE activation workspace is too small"));
        }
        let launched = k::audio_vae_alias_free_snake_upsample(
            self.stream,
            input,
            activation.alpha.as_slice(),
            activation.beta.as_slice(),
            self.upsample_filter.as_slice(),
            self.activation_upsampled.as_mut_slice(),
            STEREO,
            length,
            channels,
        );
        *self.dispatches += 1;
        launched.map_err(|e| hip_error("H3 AudioVAE alias-free SnakeBeta upsample", e))?;
        let launched = k::audio_vae_alias_free_snake_downsample(
            self.stream,
            self.activation_upsampled.as_slice(),
            self.downsample_filter.as_slice(),
            output,
            STEREO,
            length,
            channels,
        );
        *self.dispatches += 1;
        launched.map_err(|e| hip_error("H3 AudioVAE alias-free SnakeBeta downsample", e))
    }
}

/// Two distinct scratch buffers: one read, one written.
fn scratch_pair(
    scratch: &mut [DeviceBuffer<f32>; SCRATCH_BUFFERS],
    input: usize,
    output: usize,
) -> (DeviceSlice<'_, f32>, DeviceSliceMut<'_, f32>) {
    let [input, output] =
        scratch.get_disjoint_mut([input, output]).expect("distinct AudioVAE scratch buffers");
    (input.as_slice(), output.as_mut_slice())
}

/// `IsFinite`.
fn first_non_finite(values: &[f32]) -> Option<String> {
    values.iter().position(|value| !value.is_finite()).map(|index| format!("audio_pcm[{index}]"))
}

/// The loaded AudioVAE decoder (`AudioVaeDecoder`).
pub struct AudioVaeDecoder {
    latent_length: i32,
    sample_count: i32,
    buffers: Buffers,
    weights: Weights,
    /// `F32ConvGemm`: `None` when rocBLAS refused the handle, which the
    /// first GEMM reports.
    gemm: Option<RocBlas>,
    stream: Stream,
    /// `base_telemetry`.
    telemetry: AudioVaeTelemetry,
}

impl AudioVaeDecoder {
    /// `Create` for latents of `latent_frames` frames.
    pub fn create(
        inventory: &ModelInventory,
        latent_frames: i32,
        cancel: CancelCheck<'_>,
        telemetry: &mut AudioVaeTelemetry,
    ) -> Result<Self> {
        let faults_before = ProcessFaults::now();
        if !(1..=i32::MAX / HOP_LENGTH).contains(&latent_frames) {
            return Err(Error::invalid("invalid MiniMax H3 AudioVAE latent frame count"));
        }
        if cancel.is_cancelled() {
            return Err(Error::runtime("MiniMax H3 AudioVAE creation cancelled"));
        }
        let latent_length = latent_frames;
        let sample_count = latent_frames * HOP_LENGTH;
        validate_target()?;
        let stream = Stream::new().map_err(|e| hip_error("initialize MiniMax H3 AudioVAE", e))?;
        let mut staging = HostMemory::pinned(WEIGHT_STAGING_BYTES, false)
            .map_err(|e| hip_error("initialize MiniMax H3 AudioVAE", e))?;
        let gemm = RocBlas::new(&stream).ok();
        let mut base = AudioVaeTelemetry::default();
        let (mean, deviation) = read_latent_normalization(inventory)?;
        let weights = Loader {
            inventory,
            stream: &stream,
            staging: &mut staging,
            cancel,
            telemetry: &mut base,
        }
        .load_weights()?;
        let buffers =
            allocate_runtime(&stream, latent_length, sample_count, &mean, &deviation, &mut base)?;
        // `hipHostFree` of the weight staging.
        drop(staging);
        let faults = ProcessFaults::now();
        base.minor_page_faults =
            faults.minor_page_faults.saturating_sub(faults_before.minor_page_faults);
        base.major_page_faults =
            faults.major_page_faults.saturating_sub(faults_before.major_page_faults);
        *telemetry = base.clone();
        Ok(Self { latent_length, sample_count, buffers, weights, gemm, stream, telemetry: base })
    }

    /// `Decode`.
    pub fn decode(
        &mut self,
        normalized_latent: &[f32],
        cancel: CancelCheck<'_>,
        progress: AudioVaeProgress<'_>,
        telemetry: &mut AudioVaeTelemetry,
    ) -> Result<AudioWaveform> {
        let expected =
            LATENT_CHANNELS as usize * STEREO_CHANNELS as usize * self.latent_length as usize;
        if normalized_latent.len() != expected {
            return Err(Error::invalid("invalid MiniMax H3 AudioVAE decode arguments"));
        }
        let Self { latent_length, buffers, weights, gemm, stream, telemetry: base, .. } = self;
        let stream: &Stream = stream;
        let latent_length = *latent_length as u32;
        base.stage_ms.clear();
        base.first_non_finite.clear();
        base.dispatches = 0;
        let before_faults = ProcessFaults::now();
        let begin = Instant::now();
        if cancel.is_cancelled() {
            return Err(Error::runtime("MiniMax H3 AudioVAE cancelled before decode"));
        }
        stream
            .upload(normalized_latent, buffers.normalized_latent.as_mut_slice())
            .map_err(|e| hip_error("copy H3 AudioVAE normalized latent", e))?;
        let launched = k::audio_vae_prepare_latent(
            stream,
            buffers.normalized_latent.as_slice(),
            buffers.latent_mean.as_slice(),
            buffers.latent_std.as_slice(),
            buffers.latent_rows.as_mut_slice(),
            latent_length,
        );
        base.dispatches += 1;
        launched.map_err(|e| hip_error("prepare H3 AudioVAE latent", e))?;
        let mut steps = Steps {
            stream,
            gemm: gemm.as_ref(),
            columns: &mut buffers.convolution_columns,
            column_elements: buffers.convolution_column_elements,
            activation_upsampled: &mut buffers.activation_upsampled,
            upsample_filter: &weights.upsample_filter,
            downsample_filter: &weights.downsample_filter,
            dispatches: &mut base.dispatches,
        };
        let scratch = &mut buffers.scratch;
        steps.conv(
            &weights.input_projection,
            buffers.latent_rows.as_slice(),
            scratch[0].as_mut_slice(),
            latent_length,
            latent_length,
        )?;
        let (input, output) = scratch_pair(scratch, 0, 1);
        steps.conv(&weights.pre, input, output, latent_length, latent_length)?;
        let mut hidden_index = 1usize;
        let mut length = latent_length;
        for (stage_index, stage) in weights.stages.iter().enumerate() {
            // `RunStage`.
            if cancel.is_cancelled() {
                return Err(Error::runtime(format!(
                    "MiniMax H3 AudioVAE cancelled before stage {stage_index}"
                )));
            }
            let stage_begin = Instant::now();
            let output_length = length * UPSAMPLE_RATES[stage_index];
            let channels = DECODER_DIMENSION >> (stage_index + 1);
            let elements = STEREO as usize * output_length as usize * channels as usize;
            let mut order = [0usize; SCRATCH_BUFFERS];
            let mut next = 0;
            for index in 0..SCRATCH_BUFFERS {
                if index != hidden_index {
                    order[next] = index;
                    next += 1;
                }
            }
            order[next] = hidden_index;
            let [upsampled, sum, work, activated, branch] = order;

            let (input, output) = scratch_pair(scratch, hidden_index, upsampled);
            steps.conv(&stage.upsample, input, output, length, output_length)?;
            for (block, residual) in stage.residuals.iter().enumerate() {
                if cancel.is_cancelled() {
                    return Err(Error::runtime(format!(
                        "MiniMax H3 AudioVAE cancelled in stage {stage_index} block {block}"
                    )));
                }
                let target = if block == 0 { sum } else { work };
                let (input, output) = scratch_pair(scratch, upsampled, target);
                let launched = k::audio_vae_copy(stream, input, output, elements);
                *steps.dispatches += 1;
                launched.map_err(|e| hip_error("H3 AudioVAE copy", e))?;
                for pair in 0..RESIDUAL_PAIRS {
                    let (input, output) = scratch_pair(scratch, target, activated);
                    steps.activation(
                        &residual.activations[pair * 2],
                        input,
                        output,
                        output_length,
                        channels,
                    )?;
                    let (input, output) = scratch_pair(scratch, activated, branch);
                    steps.conv(
                        &residual.conv1[pair],
                        input,
                        output,
                        output_length,
                        output_length,
                    )?;
                    let (input, output) = scratch_pair(scratch, branch, activated);
                    steps.activation(
                        &residual.activations[pair * 2 + 1],
                        input,
                        output,
                        output_length,
                        channels,
                    )?;
                    let (input, output) = scratch_pair(scratch, activated, branch);
                    steps.conv(
                        &residual.conv2[pair],
                        input,
                        output,
                        output_length,
                        output_length,
                    )?;
                    let (right, values) = scratch_pair(scratch, branch, target);
                    let launched =
                        k::audio_vae_add_scaled_in_place(stream, right, values, elements, 1.0, 1.0);
                    *steps.dispatches += 1;
                    launched.map_err(|e| hip_error("H3 AudioVAE residual sum", e))?;
                }
                let scale = match block {
                    1 => Some(1.0f32),
                    2 => Some(1.0f32 / 3.0f32),
                    _ => None,
                };
                if let Some(scale) = scale {
                    let (right, values) = scratch_pair(scratch, work, sum);
                    let launched = k::audio_vae_add_scaled_in_place(
                        stream, right, values, elements, scale, scale,
                    );
                    *steps.dispatches += 1;
                    launched.map_err(|e| hip_error("H3 AudioVAE residual sum", e))?;
                }
            }
            stream
                .synchronize()
                .map_err(|e| hip_error("synchronize MiniMax H3 AudioVAE stage", e))?;
            hidden_index = sum;
            length = output_length;
            base.stage_ms.push(milliseconds(stage_begin));
            progress(stage_index as i32 + 1, STAGES as i32);
        }
        let activated_index = if hidden_index == 0 { 1 } else { 0 };
        let waveform_index = if hidden_index != 2 && activated_index != 2 { 2 } else { 3 };
        let (input, output) = scratch_pair(scratch, hidden_index, activated_index);
        steps.activation(&weights.post_activation, input, output, length, 8)?;
        let (input, output) = scratch_pair(scratch, activated_index, waveform_index);
        steps.conv(&weights.post, input, output, length, length)?;
        let launched = k::audio_vae_clip_and_reorder(
            stream,
            scratch[waveform_index].as_slice(),
            buffers.channel_major_output.as_mut_slice(),
            length,
        );
        base.dispatches += 1;
        launched.map_err(|e| hip_error("clip H3 AudioVAE waveform", e))?;
        let mut pcm = vec![0.0f32; STEREO as usize * length as usize];
        stream
            .download(buffers.channel_major_output.slice(0..pcm.len()), &mut pcm)
            .map_err(|e| hip_error("read H3 AudioVAE waveform", e))?;
        base.decode_ms = milliseconds(begin);
        let after_faults = ProcessFaults::now();
        base.minor_page_faults =
            after_faults.minor_page_faults.saturating_sub(before_faults.minor_page_faults);
        base.major_page_faults =
            after_faults.major_page_faults.saturating_sub(before_faults.major_page_faults);
        base.swap_bytes = base.swap_bytes.max(after_faults.swap_bytes);
        if let Some(position) = first_non_finite(&pcm) {
            let message = format!("MiniMax H3 AudioVAE produced non-finite PCM at {position}");
            base.first_non_finite = position;
            return Err(Error::runtime(message));
        }
        *telemetry = base.clone();
        Ok(AudioWaveform {
            channels: STEREO_CHANNELS,
            samples: length as i32,
            sample_rate: SAMPLE_RATE,
            pcm,
        })
    }

    pub fn latent_frames(&self) -> i32 {
        self.latent_length
    }

    pub fn samples(&self) -> i32 {
        self.sample_count
    }
}
