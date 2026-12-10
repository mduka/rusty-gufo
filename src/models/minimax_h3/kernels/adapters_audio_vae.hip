// Flat launchers of the MiniMax H3 audio VAE decoder kernels
// (adapters_audio_vae.hpp): this translation unit includes Gufo's
// audio_vae_ops.hip.hpp once, so its kernels compile here, and forwards
// every launcher to Gufo's.
#include "src/models/minimax_h3/audio_vae_ops.hip.hpp"
#include "src/models/minimax_h3/kernels/adapters_audio_vae.hpp"

namespace gufo::minimax_h3::flat::audio_vae_ops {

void LaunchPrepareLatent(const float* normalized, const float* mean,
                         const float* deviation, float* output,
                         std::uint32_t length, hipStream_t stream) {
  ::gufo::minimax_h3::audio_vae_ops::LaunchPrepareLatent(
      normalized, mean, deviation, output, length, stream);
}

void LaunchWeightNorm(const float* vector, const float* magnitude,
                      float* output, std::uint32_t outer, std::uint32_t inner,
                      hipStream_t stream) {
  ::gufo::minimax_h3::audio_vae_ops::LaunchWeightNorm(vector, magnitude, output,
                                                      outer, inner, stream);
}

void LaunchWeightNormTranspose(const float* vector, const float* magnitude,
                               float* output, std::uint32_t input_channels,
                               std::uint32_t output_channels,
                               std::uint32_t kernel, hipStream_t stream) {
  ::gufo::minimax_h3::audio_vae_ops::LaunchWeightNormTranspose(
      vector, magnitude, output, input_channels, output_channels, kernel,
      stream);
}

void LaunchConv1dIm2Col(const float* input, float* columns, std::uint32_t batch,
                        std::uint32_t input_length,
                        std::uint32_t input_channels,
                        std::uint32_t output_length, std::uint32_t kernel,
                        std::uint32_t padding, std::uint32_t dilation,
                        hipStream_t stream) {
  ::gufo::minimax_h3::audio_vae_ops::LaunchConv1dIm2Col(
      input, columns, batch, input_length, input_channels, output_length,
      kernel, padding, dilation, stream);
}

void LaunchConvTranspose1dIm2Col(const float* input, float* columns,
                                 std::uint32_t batch,
                                 std::uint32_t input_length,
                                 std::uint32_t input_channels,
                                 std::uint32_t output_length,
                                 std::uint32_t kernel, std::uint32_t stride,
                                 std::uint32_t padding, hipStream_t stream) {
  ::gufo::minimax_h3::audio_vae_ops::LaunchConvTranspose1dIm2Col(
      input, columns, batch, input_length, input_channels, output_length,
      kernel, stride, padding, stream);
}

void LaunchAddConvBias(float* output, const float* bias, std::size_t rows,
                       std::uint32_t columns, hipStream_t stream) {
  ::gufo::minimax_h3::audio_vae_ops::LaunchAddConvBias(output, bias, rows,
                                                       columns, stream);
}

void LaunchConv1d(const float* input, const float* weight, const float* bias,
                  float* output, std::uint32_t batch,
                  std::uint32_t input_length, std::uint32_t input_channels,
                  std::uint32_t output_length, std::uint32_t output_channels,
                  std::uint32_t kernel, std::uint32_t padding,
                  std::uint32_t dilation, hipStream_t stream) {
  ::gufo::minimax_h3::audio_vae_ops::LaunchConv1d(
      input, weight, bias, output, batch, input_length, input_channels,
      output_length, output_channels, kernel, padding, dilation, stream);
}

void LaunchConvTranspose1d(const float* input, const float* weight,
                           const float* bias, float* output,
                           std::uint32_t batch, std::uint32_t input_length,
                           std::uint32_t input_channels,
                           std::uint32_t output_length,
                           std::uint32_t output_channels, std::uint32_t kernel,
                           std::uint32_t stride, std::uint32_t padding,
                           hipStream_t stream) {
  ::gufo::minimax_h3::audio_vae_ops::LaunchConvTranspose1d(
      input, weight, bias, output, batch, input_length, input_channels,
      output_length, output_channels, kernel, stride, padding, stream);
}

void LaunchAliasFreeSnake(const float* input, const float* alpha_log,
                          const float* beta_log, const float* upsample_filter,
                          const float* downsample_filter, float* output,
                          std::uint32_t batch, std::uint32_t length,
                          std::uint32_t channels, hipStream_t stream) {
  ::gufo::minimax_h3::audio_vae_ops::LaunchAliasFreeSnake(
      input, alpha_log, beta_log, upsample_filter, downsample_filter, output,
      batch, length, channels, stream);
}

void LaunchAliasFreeSnakeUpsample(const float* input, const float* alpha_log,
                                  const float* beta_log,
                                  const float* upsample_filter,
                                  float* activated, std::uint32_t batch,
                                  std::uint32_t length, std::uint32_t channels,
                                  hipStream_t stream) {
  ::gufo::minimax_h3::audio_vae_ops::LaunchAliasFreeSnakeUpsample(
      input, alpha_log, beta_log, upsample_filter, activated, batch, length,
      channels, stream);
}

void LaunchAliasFreeSnakeDownsample(const float* activated,
                                    const float* downsample_filter,
                                    float* output, std::uint32_t batch,
                                    std::uint32_t length,
                                    std::uint32_t channels,
                                    hipStream_t stream) {
  ::gufo::minimax_h3::audio_vae_ops::LaunchAliasFreeSnakeDownsample(
      activated, downsample_filter, output, batch, length, channels, stream);
}

void LaunchCopy(const float* input, float* output, std::size_t elements,
                hipStream_t stream) {
  ::gufo::minimax_h3::audio_vae_ops::LaunchCopy(input, output, elements,
                                                stream);
}

void LaunchAddScaled(const float* left, const float* right, float* output,
                     std::size_t elements, float left_scale, float right_scale,
                     hipStream_t stream) {
  ::gufo::minimax_h3::audio_vae_ops::LaunchAddScaled(
      left, right, output, elements, left_scale, right_scale, stream);
}

void LaunchClipAndReorder(const float* input, float* channel_major,
                          std::uint32_t samples, hipStream_t stream) {
  ::gufo::minimax_h3::audio_vae_ops::LaunchClipAndReorder(input, channel_major,
                                                          samples, stream);
}

}  // namespace gufo::minimax_h3::flat::audio_vae_ops
