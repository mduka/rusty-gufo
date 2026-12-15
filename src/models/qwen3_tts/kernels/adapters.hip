#include <cstddef>
#include <stdexcept>

#include "src/models/qwen3_tts/hip/encoder_ops.hpp"
#include "src/models/qwen3_tts/hip/talker_ops.hpp"
#include "src/models/qwen3_tts/kernels/adapters.hpp"

namespace gufo::models::qwen3_tts::hip {

bool LaunchBfloat16GemvGroupedFlat(const void* weights0, float* output0,
                                   std::size_t rows0, const void* weights1,
                                   float* output1, std::size_t rows1,
                                   const void* weights2, float* output2,
                                   std::size_t rows2,
                                   const void* inputs_bfloat16,
                                   std::size_t batch, std::size_t columns,
                                   hipStream_t stream) {
  const Bfloat16GemvGroup groups[kBfloat16GemvMaxGroups] = {
      {weights0, output0, rows0},
      {weights1, output1, rows1},
      {weights2, output2, rows2},
  };
  const std::size_t count = weights2 == nullptr ? 2 : 3;
  return LaunchBfloat16GemvGrouped(groups, count, inputs_bfloat16, batch,
                                   columns, stream);
}

void LaunchEncoderConv1dIm2ColFlat(
    const float* input, float* columns, std::size_t input_length,
    std::size_t input_channels, std::size_t output_length, std::size_t kernel,
    std::size_t stride, std::size_t dilation, std::size_t left_padding,
    std::uint32_t padding_mode, hipStream_t stream) {
  if (padding_mode > static_cast<std::uint32_t>(EncoderPaddingMode::kReflect))
    throw std::invalid_argument("unknown Qwen3-TTS encoder padding mode");
  LaunchEncoderConv1dIm2Col(
      input, columns, input_length, input_channels, output_length, kernel,
      stride, dilation, left_padding,
      static_cast<EncoderPaddingMode>(padding_mode), stream);
}

void LaunchBatchedCodecEmbeddingSumList(
    const void* const* embedding_tables_bfloat16, void* device_tables,
    const std::uint32_t* codes, const float* text_embedding, float* output,
    std::size_t frames, std::size_t groups, std::size_t hidden_size,
    hipStream_t stream) {
  // A pageable copy: the host list may be released once this returns.
  const hipError_t copied = hipMemcpyAsync(
      device_tables, embedding_tables_bfloat16, groups * sizeof(const void*),
      hipMemcpyHostToDevice, stream);
  if (copied != hipSuccess)
    throw std::runtime_error("cannot copy Qwen3-TTS codec table pointers");
  LaunchBatchedCodecEmbeddingSum(
      reinterpret_cast<const void* const*>(device_tables), codes,
      text_embedding, output, frames, groups, hidden_size, stream);
}

bool LaunchSamplePredictorTokenFlat(
    const float* logits, std::uint32_t vocab_size, bool round_bfloat16,
    const std::uint32_t* params, const std::uint64_t* uniform,
    std::uint32_t* out_code, std::uint32_t* nonfinite_flag,
    hipStream_t stream) {
  // The Rust side writes the four words in field order.
  static_assert(sizeof(PredictorSampleParams) == 4 * sizeof(std::uint32_t));
  static_assert(alignof(PredictorSampleParams) <= alignof(std::uint32_t));
  static_assert(offsetof(PredictorSampleParams, top_k) == 0);
  static_assert(offsetof(PredictorSampleParams, top_p) == 4);
  static_assert(offsetof(PredictorSampleParams, temperature) == 8);
  static_assert(offsetof(PredictorSampleParams, sample) == 12);
  static_assert(sizeof(double) == sizeof(std::uint64_t));
  return LaunchSamplePredictorToken(
      logits, vocab_size, round_bfloat16,
      reinterpret_cast<const PredictorSampleParams*>(params),
      reinterpret_cast<const double*>(uniform), out_code, nonfinite_flag,
      stream);
}

}  // namespace gufo::models::qwen3_tts::hip
