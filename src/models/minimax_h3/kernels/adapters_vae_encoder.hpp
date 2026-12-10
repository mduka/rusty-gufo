// Flat launchers of the MiniMax H3 VisualVAE encoder's kernels: Gufo
// v0.40.0's src/models/minimax_h3/video_vae_encoder_ops.hip.hpp defines them
// as `static __global__` kernels behind `inline` launchers, and its
// video_vae_encoder.hip adds AddBiasKernel with LaunchAddBias in an anonymous
// namespace. These out-of-line launchers in adapters_vae_encoder.hip, the one
// translation unit that includes both, forward to Gufo's with the same
// parameters, so the kernels launch with Gufo's grids. Fixes belong to the
// VAE work package (WP5).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::minimax_h3::flat::video_vae_encoder_ops {

void LaunchFlattenCausalWeight(const float* source, float* destination,
                               std::uint32_t out_channels,
                               std::uint32_t in_channels, std::uint32_t taps,
                               std::uint32_t temporal, hipStream_t stream);
void LaunchIm2ColReflect(const float* input, float* columns,
                         std::uint32_t in_height, std::uint32_t in_width,
                         std::uint32_t out_height, std::uint32_t out_width,
                         std::uint32_t channels, std::uint32_t stride,
                         std::int32_t pad_top, std::int32_t pad_left,
                         std::uint32_t base, std::uint32_t count,
                         hipStream_t stream);
void LaunchGroupNormSilu(const float* input, const float* weight,
                         const float* bias, float* sums, float* squares,
                         float* means, float* inverses, float* output,
                         std::uint32_t positions, std::uint32_t channels,
                         std::uint32_t groups, float epsilon,
                         hipStream_t stream);
void LaunchAddInPlace(float* destination, const float* source,
                      std::size_t elements, hipStream_t stream);

}  // namespace gufo::minimax_h3::flat::video_vae_encoder_ops

namespace gufo::minimax_h3::flat::video_vae_encoder {

/// video_vae_encoder.hip's LaunchAddBias: `output[p][c] += bias[c]` over
/// `batch` positions of `channels` floats.
void LaunchAddBias(float* output, const float* bias, std::uint32_t batch,
                   std::uint32_t channels, hipStream_t stream);

}  // namespace gufo::minimax_h3::flat::video_vae_encoder
