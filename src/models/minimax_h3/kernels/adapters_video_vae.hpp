// Flat launchers of the MiniMax H3 VisualVAE decoder kernels: Gufo v0.40.0's
// src/models/minimax_h3/video_vae_ops.hip.hpp defines them as `static
// __global__` kernels behind `inline` launchers, which would compile into the
// generated shim's translation unit (no code-object anchor). These out-of-line
// launchers in adapters_video_vae.hip, the one translation unit that includes
// the header, forward to Gufo's with the same parameters, so the kernels
// launch with Gufo's grids. Fixes belong to WP5 (VAEs and conditioning).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::minimax_h3::flat::video_vae_ops {

void LaunchAddBias(float* values, const float* bias, std::uint32_t rows,
                   std::uint32_t width, hipStream_t stream);
void LaunchPrepareTile(const float* normalized, const float* mean,
                       const float* deviation, float* rows,
                       std::uint32_t latent_time, std::uint32_t latent_height,
                       std::uint32_t latent_width, std::uint32_t start_time,
                       std::uint32_t start_y, std::uint32_t start_x,
                       std::uint32_t tile_time, std::uint32_t tile_height,
                       std::uint32_t tile_width, std::uint32_t channels,
                       hipStream_t stream);
void LaunchRope(float* cosine, float* sine, std::uint32_t patches,
                std::uint32_t sequence, std::uint32_t tile_time,
                std::uint32_t tile_height, std::uint32_t tile_width,
                hipStream_t stream);
void LaunchRmsNorm(const float* input, const float* weight, float* output,
                   std::uint32_t rows, std::uint32_t width, float epsilon,
                   hipStream_t stream);
void LaunchLayerNorm(const float* input, const float* weight, const float* bias,
                     float* output, std::uint32_t rows, std::uint32_t width,
                     float epsilon, hipStream_t stream);
void LaunchVideoQkvRope(const float* qkv, const float* bias,
                        const float* cosine, const float* sine, float* query,
                        float* key, float* value, std::uint32_t rows,
                        std::uint32_t heads, std::uint32_t head_dimension,
                        std::uint32_t rope_half, float epsilon,
                        hipStream_t stream);
void LaunchSoftmaxScoresInPlace(float* scores, std::uint32_t rows,
                                std::uint32_t heads, hipStream_t stream);
void LaunchSwiGlu(const float* fused, const float* bias, float* output,
                  std::uint32_t rows, std::uint32_t width, hipStream_t stream);
void LaunchScaleAdd(float* residual, const float* branch, const float* bias,
                    const float* scale, std::uint32_t rows, std::uint32_t width,
                    hipStream_t stream);
void LaunchUnpackRgb(const float* projected, const std::int32_t* frames,
                     float* rgb, std::uint32_t frame_count,
                     std::uint32_t tile_height, std::uint32_t tile_width,
                     std::uint32_t output_frames, hipStream_t stream);

}  // namespace gufo::minimax_h3::flat::video_vae_ops
