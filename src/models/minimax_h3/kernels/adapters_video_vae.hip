// Flat launchers of the MiniMax H3 VisualVAE decoder kernels
// (adapters_video_vae.hpp): this translation unit includes Gufo's
// video_vae_ops.hip.hpp once, so its kernels compile here, and forwards
// every launcher to Gufo's.
#include "src/models/minimax_h3/kernels/adapters_video_vae.hpp"
#include "src/models/minimax_h3/video_vae_ops.hip.hpp"

namespace gufo::minimax_h3::flat::video_vae_ops {

void LaunchAddBias(float* values, const float* bias, std::uint32_t rows,
                   std::uint32_t width, hipStream_t stream) {
  ::gufo::minimax_h3::video_vae_ops::LaunchAddBias(values, bias, rows, width,
                                                   stream);
}

void LaunchPrepareTile(const float* normalized, const float* mean,
                       const float* deviation, float* rows,
                       std::uint32_t latent_time, std::uint32_t latent_height,
                       std::uint32_t latent_width, std::uint32_t start_time,
                       std::uint32_t start_y, std::uint32_t start_x,
                       std::uint32_t tile_time, std::uint32_t tile_height,
                       std::uint32_t tile_width, std::uint32_t channels,
                       hipStream_t stream) {
  ::gufo::minimax_h3::video_vae_ops::LaunchPrepareTile(
      normalized, mean, deviation, rows, latent_time, latent_height,
      latent_width, start_time, start_y, start_x, tile_time, tile_height,
      tile_width, channels, stream);
}

void LaunchRope(float* cosine, float* sine, std::uint32_t patches,
                std::uint32_t sequence, std::uint32_t tile_time,
                std::uint32_t tile_height, std::uint32_t tile_width,
                hipStream_t stream) {
  ::gufo::minimax_h3::video_vae_ops::LaunchRope(cosine, sine, patches, sequence,
                                                tile_time, tile_height,
                                                tile_width, stream);
}

void LaunchRmsNorm(const float* input, const float* weight, float* output,
                   std::uint32_t rows, std::uint32_t width, float epsilon,
                   hipStream_t stream) {
  ::gufo::minimax_h3::video_vae_ops::LaunchRmsNorm(input, weight, output, rows,
                                                   width, epsilon, stream);
}

void LaunchLayerNorm(const float* input, const float* weight, const float* bias,
                     float* output, std::uint32_t rows, std::uint32_t width,
                     float epsilon, hipStream_t stream) {
  ::gufo::minimax_h3::video_vae_ops::LaunchLayerNorm(
      input, weight, bias, output, rows, width, epsilon, stream);
}

void LaunchVideoQkvRope(const float* qkv, const float* bias,
                        const float* cosine, const float* sine, float* query,
                        float* key, float* value, std::uint32_t rows,
                        std::uint32_t heads, std::uint32_t head_dimension,
                        std::uint32_t rope_half, float epsilon,
                        hipStream_t stream) {
  ::gufo::minimax_h3::video_vae_ops::LaunchVideoQkvRope(
      qkv, bias, cosine, sine, query, key, value, rows, heads, head_dimension,
      rope_half, epsilon, stream);
}

void LaunchSoftmaxScoresInPlace(float* scores, std::uint32_t rows,
                                std::uint32_t heads, hipStream_t stream) {
  ::gufo::minimax_h3::video_vae_ops::LaunchSoftmaxScoresInPlace(scores, rows,
                                                                heads, stream);
}

void LaunchSwiGlu(const float* fused, const float* bias, float* output,
                  std::uint32_t rows, std::uint32_t width, hipStream_t stream) {
  ::gufo::minimax_h3::video_vae_ops::LaunchSwiGlu(fused, bias, output, rows,
                                                  width, stream);
}

void LaunchScaleAdd(float* residual, const float* branch, const float* bias,
                    const float* scale, std::uint32_t rows, std::uint32_t width,
                    hipStream_t stream) {
  ::gufo::minimax_h3::video_vae_ops::LaunchScaleAdd(residual, branch, bias,
                                                    scale, rows, width, stream);
}

void LaunchUnpackRgb(const float* projected, const std::int32_t* frames,
                     float* rgb, std::uint32_t frame_count,
                     std::uint32_t tile_height, std::uint32_t tile_width,
                     std::uint32_t output_frames, hipStream_t stream) {
  ::gufo::minimax_h3::video_vae_ops::LaunchUnpackRgb(
      projected, frames, rgb, frame_count, tile_height, tile_width,
      output_frames, stream);
}

}  // namespace gufo::minimax_h3::flat::video_vae_ops
