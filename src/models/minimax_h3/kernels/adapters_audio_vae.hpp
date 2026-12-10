// Flat launchers of the MiniMax H3 audio VAE decoder kernels: Gufo v0.40.0's
// src/models/minimax_h3/audio_vae_ops.hip.hpp defines them as `static
// __global__` kernels behind `inline` launchers, which would compile into the
// generated shim's translation unit (no code-object anchor). These out-of-line
// launchers in adapters_audio_vae.hip, the one translation unit that includes
// the header, forward to Gufo's with the same parameters, so the kernels
// launch with Gufo's grids. Fixes belong to WP5 (VAEs and conditioning).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::minimax_h3::flat::audio_vae_ops {

void LaunchPrepareLatent(const float* normalized, const float* mean,
                         const float* deviation, float* output,
                         std::uint32_t length, hipStream_t stream);
void LaunchWeightNorm(const float* vector, const float* magnitude,
                      float* output, std::uint32_t outer, std::uint32_t inner,
                      hipStream_t stream);
void LaunchWeightNormTranspose(const float* vector, const float* magnitude,
                               float* output, std::uint32_t input_channels,
                               std::uint32_t output_channels,
                               std::uint32_t kernel, hipStream_t stream);
void LaunchConv1dIm2Col(const float* input, float* columns, std::uint32_t batch,
                        std::uint32_t input_length,
                        std::uint32_t input_channels,
                        std::uint32_t output_length, std::uint32_t kernel,
                        std::uint32_t padding, std::uint32_t dilation,
                        hipStream_t stream);
void LaunchConvTranspose1dIm2Col(const float* input, float* columns,
                                 std::uint32_t batch,
                                 std::uint32_t input_length,
                                 std::uint32_t input_channels,
                                 std::uint32_t output_length,
                                 std::uint32_t kernel, std::uint32_t stride,
                                 std::uint32_t padding, hipStream_t stream);
void LaunchAddConvBias(float* output, const float* bias, std::size_t rows,
                       std::uint32_t columns, hipStream_t stream);
void LaunchConv1d(const float* input, const float* weight, const float* bias,
                  float* output, std::uint32_t batch,
                  std::uint32_t input_length, std::uint32_t input_channels,
                  std::uint32_t output_length, std::uint32_t output_channels,
                  std::uint32_t kernel, std::uint32_t padding,
                  std::uint32_t dilation, hipStream_t stream);
void LaunchConvTranspose1d(const float* input, const float* weight,
                           const float* bias, float* output,
                           std::uint32_t batch, std::uint32_t input_length,
                           std::uint32_t input_channels,
                           std::uint32_t output_length,
                           std::uint32_t output_channels, std::uint32_t kernel,
                           std::uint32_t stride, std::uint32_t padding,
                           hipStream_t stream);
void LaunchAliasFreeSnake(const float* input, const float* alpha_log,
                          const float* beta_log, const float* upsample_filter,
                          const float* downsample_filter, float* output,
                          std::uint32_t batch, std::uint32_t length,
                          std::uint32_t channels, hipStream_t stream);
void LaunchAliasFreeSnakeUpsample(const float* input, const float* alpha_log,
                                  const float* beta_log,
                                  const float* upsample_filter,
                                  float* activated, std::uint32_t batch,
                                  std::uint32_t length, std::uint32_t channels,
                                  hipStream_t stream);
void LaunchAliasFreeSnakeDownsample(const float* activated,
                                    const float* downsample_filter,
                                    float* output, std::uint32_t batch,
                                    std::uint32_t length,
                                    std::uint32_t channels, hipStream_t stream);
void LaunchCopy(const float* input, float* output, std::size_t elements,
                hipStream_t stream);
void LaunchAddScaled(const float* left, const float* right, float* output,
                     std::size_t elements, float left_scale, float right_scale,
                     hipStream_t stream);
void LaunchClipAndReorder(const float* input, float* channel_major,
                          std::uint32_t samples, hipStream_t stream);

}  // namespace gufo::minimax_h3::flat::audio_vae_ops
