// Flat launchers for the Qwen3-ASR text kernels (adapters.hpp).
#include "src/models/qwen3_asr/kernels/adapters.hpp"

#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "src/models/qwen3_asr/hip/text_ops.hpp"

namespace gufo::models::qwen3_asr::hip {
namespace {

using GemvTensors = std::array<TextDecodeGemvTensor, kTextDecodeGemvMaxTensors>;

/// The tensors of a flat GEMV call and their count; zero when a weight
/// comes without its output or the reverse.
std::uint32_t FlatTensors(const void* weights0, float* output0,
                          std::uint32_t rows0, const void* weights1,
                          float* output1, std::uint32_t rows1,
                          const void* weights2, float* output2,
                          std::uint32_t rows2, GemvTensors* tensors) {
  if ((weights1 == nullptr) != (output1 == nullptr) ||
      (weights2 == nullptr) != (output2 == nullptr)) {
    return 0U;
  }
  *tensors = {{
      {weights0, output0, rows0},
      {weights1, output1, rows1},
      {weights2, output2, rows2},
  }};
  return weights1 == nullptr ? 1U : (weights2 == nullptr ? 2U : 3U);
}

/// The slot table of a batched launch; false for no slots or more than
/// kTextMaxBatchSlots.
bool SlotArgs(float* const* key_caches, float* const* value_caches,
              const std::uint32_t* positions, const std::uint32_t* capacities,
              std::uint32_t slots, TextSlotAttentionArgs* args) {
  if (slots == 0U || slots > kTextMaxBatchSlots) {
    return false;
  }
  *args = {};
  args->slots = slots;
  for (std::uint32_t slot = 0U; slot < slots; ++slot) {
    args->key_caches[slot] = key_caches[slot];
    args->value_caches[slot] = value_caches[slot];
    args->positions[slot] = positions[slot];
    args->capacities[slot] = capacities[slot];
  }
  return true;
}

}  // namespace

bool LaunchTextDecodeGemvFlat(const void* weights0_bfloat16, float* output0,
                              std::uint32_t rows0,
                              const void* weights1_bfloat16, float* output1,
                              std::uint32_t rows1,
                              const void* weights2_bfloat16, float* output2,
                              std::uint32_t rows2, const void* input_bfloat16,
                              std::size_t columns, hipStream_t stream) {
  GemvTensors tensors{};
  const std::uint32_t count =
      FlatTensors(weights0_bfloat16, output0, rows0, weights1_bfloat16,
                  output1, rows1, weights2_bfloat16, output2, rows2, &tensors);
  return count != 0U && LaunchTextDecodeGemv(tensors.data(), count,
                                             input_bfloat16, columns, stream);
}

bool LaunchTextDecodeGemvBatchedFlat(
    const void* weights0_bfloat16, float* output0, std::uint32_t rows0,
    const void* weights1_bfloat16, float* output1, std::uint32_t rows1,
    const void* weights2_bfloat16, float* output2, std::uint32_t rows2,
    const void* inputs_bfloat16, std::size_t batch, std::size_t columns,
    hipStream_t stream) {
  GemvTensors tensors{};
  const std::uint32_t count =
      FlatTensors(weights0_bfloat16, output0, rows0, weights1_bfloat16,
                  output1, rows1, weights2_bfloat16, output2, rows2, &tensors);
  return count != 0U &&
         LaunchTextDecodeGemvBatched(tensors.data(), count, inputs_bfloat16,
                                     batch, columns, stream);
}

bool LaunchTextQkNormRoPEBatchedFlat(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim, float rope_theta,
    float epsilon, float* const* key_caches, float* const* value_caches,
    const std::uint32_t* positions, const std::uint32_t* capacities,
    std::uint32_t slots, std::uint32_t layer_index, hipStream_t stream) {
  TextSlotAttentionArgs args{};
  return SlotArgs(key_caches, value_caches, positions, capacities, slots,
                  &args) &&
         LaunchTextQkNormRoPEBatched(query, key, value, query_weight,
                                     key_weight, num_heads,
                                     num_key_value_heads, head_dim, rope_theta,
                                     epsilon, args, layer_index, stream);
}

bool LaunchTextAttentionBatchedFlat(
    const float* query, float* out_context, void* out_context_bfloat16,
    const float* const* key_caches, const float* const* value_caches,
    const std::uint32_t* positions, const std::uint32_t* capacities,
    std::uint32_t slots, std::uint32_t layer_index, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    std::uint32_t max_sequence, hipStream_t stream) {
  // The attention kernel only reads the caches; the shared slot table holds
  // them as the writable pointers of LaunchTextQkNormRoPEBatched.
  std::array<float*, kTextMaxBatchSlots> keys{};
  std::array<float*, kTextMaxBatchSlots> values{};
  if (slots == 0U || slots > kTextMaxBatchSlots) {
    return false;
  }
  for (std::uint32_t slot = 0U; slot < slots; ++slot) {
    keys[slot] = const_cast<float*>(key_caches[slot]);
    values[slot] = const_cast<float*>(value_caches[slot]);
  }
  TextSlotAttentionArgs args{};
  return SlotArgs(keys.data(), values.data(), positions, capacities, slots,
                  &args) &&
         LaunchTextAttentionBatched(query, out_context, out_context_bfloat16,
                                    args, layer_index, num_heads,
                                    num_key_value_heads, head_dim, max_sequence,
                                    stream);
}

}  // namespace gufo::models::qwen3_asr::hip
