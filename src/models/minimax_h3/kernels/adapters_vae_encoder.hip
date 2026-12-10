// Flat launchers of the MiniMax H3 VisualVAE encoder's kernels
// (adapters_vae_encoder.hpp). This translation unit includes the trimmed
// video_vae_encoder.hip once, which includes video_vae_encoder_ops.hip.hpp,
// so the encoder's kernels compile here as in Gufo's video_vae_encoder.hip,
// and forwards every launcher to Gufo's.
#include "src/models/minimax_h3/kernels/adapters_vae_encoder.hpp"
#include "src/models/minimax_h3/video_vae_encoder.hip"

namespace gufo::minimax_h3::flat::video_vae_encoder_ops {

void LaunchFlattenCausalWeight(const float* source, float* destination,
                               std::uint32_t out_channels,
                               std::uint32_t in_channels, std::uint32_t taps,
                               std::uint32_t temporal, hipStream_t stream) {
  ::gufo::minimax_h3::video_vae_encoder_ops::LaunchFlattenCausalWeight(
      source, destination, out_channels, in_channels, taps, temporal, stream);
}

void LaunchIm2ColReflect(const float* input, float* columns,
                         std::uint32_t in_height, std::uint32_t in_width,
                         std::uint32_t out_height, std::uint32_t out_width,
                         std::uint32_t channels, std::uint32_t stride,
                         std::int32_t pad_top, std::int32_t pad_left,
                         std::uint32_t base, std::uint32_t count,
                         hipStream_t stream) {
  ::gufo::minimax_h3::video_vae_encoder_ops::LaunchIm2ColReflect(
      input, columns, in_height, in_width, out_height, out_width, channels,
      stride, pad_top, pad_left, base, count, stream);
}

void LaunchGroupNormSilu(const float* input, const float* weight,
                         const float* bias, float* sums, float* squares,
                         float* means, float* inverses, float* output,
                         std::uint32_t positions, std::uint32_t channels,
                         std::uint32_t groups, float epsilon,
                         hipStream_t stream) {
  ::gufo::minimax_h3::video_vae_encoder_ops::LaunchGroupNormSilu(
      input, weight, bias, sums, squares, means, inverses, output, positions,
      channels, groups, epsilon, stream);
}

void LaunchAddInPlace(float* destination, const float* source,
                      std::size_t elements, hipStream_t stream) {
  ::gufo::minimax_h3::video_vae_encoder_ops::LaunchAddInPlace(
      destination, source, elements, stream);
}

}  // namespace gufo::minimax_h3::flat::video_vae_encoder_ops

namespace gufo::minimax_h3::flat::video_vae_encoder {

void LaunchAddBias(float* output, const float* bias, std::uint32_t batch,
                   std::uint32_t channels, hipStream_t stream) {
  ::gufo::minimax_h3::LaunchAddBias(output, bias, batch, channels, stream);
}

}  // namespace gufo::minimax_h3::flat::video_vae_encoder
