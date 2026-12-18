#include <cstddef>
#include <stdexcept>

#include "src/families/qwen/eager/eager_ops.hpp"
#include "src/models/qwen3_tts/hip/encoder_ops.hpp"
#include "src/models/qwen3_tts/kernels/adapters.hpp"

namespace gufo::models::qwen3_tts::hip {

// The talker is a Qwen3 decoder: its BF16 operators are the shared ones.
using namespace ::gufo::qwen::eager;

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
    bool per_frame_text, hipStream_t stream) {
  // A pageable copy: the host list may be released once this returns.
  const hipError_t copied = hipMemcpyAsync(
      device_tables, embedding_tables_bfloat16, groups * sizeof(const void*),
      hipMemcpyHostToDevice, stream);
  if (copied != hipSuccess)
    throw std::runtime_error("cannot copy Qwen3-TTS codec table pointers");
  LaunchBatchedCodecEmbeddingSum(
      reinterpret_cast<const void* const*>(device_tables), codes,
      text_embedding, output, frames, groups, hidden_size, stream,
      per_frame_text);
}

namespace {

/// The slot arguments of `slots` host-listed caches, or false for more
/// slots than `BatchedSlotAttentionArgs` holds.
bool SlotArgs(const float* const* key_caches, const float* const* value_caches,
              const std::uint32_t* positions, const std::uint32_t* capacities,
              std::uint32_t slots, std::uint32_t tokens_per_slot,
              BatchedSlotAttentionArgs* args) {
  if (slots == 0 || slots > kBfloat16MaxBatchSlots)
    return false;
  args->slots = slots;
  args->tokens_per_slot = tokens_per_slot;
  for (std::uint32_t slot = 0; slot < slots; ++slot) {
    // The kernels take mutable caches; the attention only reads them.
    args->key_caches[slot] = const_cast<float*>(key_caches[slot]);
    args->value_caches[slot] = const_cast<float*>(value_caches[slot]);
    args->positions[slot] = positions[slot];
    args->capacities[slot] = capacities[slot];
  }
  return true;
}

}  // namespace

bool LaunchBfloat16QkNormRoPEBatchedList(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, float* const* key_caches,
    float* const* value_caches, const std::uint32_t* positions,
    const std::uint32_t* capacities, std::uint32_t slots,
    std::uint32_t tokens_per_slot, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim, float rope_theta,
    float epsilon, std::uint32_t layer_index, hipStream_t stream) {
  BatchedSlotAttentionArgs args{};
  if (!SlotArgs(key_caches, value_caches, positions, capacities, slots,
                tokens_per_slot, &args))
    return false;
  return LaunchBfloat16QkNormRoPEBatched(
      query, key, value, query_weight, key_weight, args, num_heads,
      num_key_value_heads, head_dim, rope_theta, epsilon, layer_index, stream);
}

void LaunchBfloat16AttentionBatchedList(
    const float* query, void* output_bfloat16, const float* const* key_caches,
    const float* const* value_caches, const std::uint32_t* positions,
    const std::uint32_t* capacities, std::uint32_t slots,
    std::uint32_t tokens_per_slot, std::size_t layer, std::size_t heads,
    std::size_t kv_heads, std::size_t head_dim, hipStream_t stream) {
  BatchedSlotAttentionArgs args{};
  if (!SlotArgs(key_caches, value_caches, positions, capacities, slots,
                tokens_per_slot, &args))
    throw std::invalid_argument(
        "unsupported Qwen3-TTS batched attention slot count");
  LaunchBfloat16AttentionBatched(query, output_bfloat16, args, layer, heads,
                                 kv_heads, head_dim, stream);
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

void LaunchSaveKvPrefixBf16Flat(const float* key_cache,
                                const float* value_cache, void* snapshot_key,
                                void* snapshot_value, std::size_t total_heads,
                                std::size_t capacity, std::size_t tokens,
                                std::size_t head_dim, hipStream_t stream) {
  LaunchSaveKvPrefixBf16(key_cache, value_cache,
                         static_cast<std::uint16_t*>(snapshot_key),
                         static_cast<std::uint16_t*>(snapshot_value),
                         total_heads, capacity, tokens, head_dim, stream);
}

void LaunchRestoreKvPrefixBf16Flat(const void* snapshot_key,
                                   const void* snapshot_value, float* key_cache,
                                   float* value_cache, std::size_t total_heads,
                                   std::size_t capacity,
                                   std::size_t snapshot_tokens,
                                   std::size_t copy_tokens,
                                   std::size_t head_dim, hipStream_t stream) {
  LaunchRestoreKvPrefixBf16(static_cast<const std::uint16_t*>(snapshot_key),
                            static_cast<const std::uint16_t*>(snapshot_value),
                            key_cache, value_cache, total_heads, capacity,
                            snapshot_tokens, copy_tokens, head_dim, stream);
}

}  // namespace gufo::models::qwen3_tts::hip
