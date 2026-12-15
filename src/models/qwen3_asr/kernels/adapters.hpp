// Flat launchers for the Qwen3-ASR text kernels. The Rust launcher contract
// (launch.toml) describes buffers and host arrays but not tables of device
// pointers, so these take each tensor or slot as separate arguments and
// build the tables text_ops.hip's launchers take.
#ifndef GUFO_MODELS_QWEN3_ASR_KERNELS_ADAPTERS_HPP_
#define GUFO_MODELS_QWEN3_ASR_KERNELS_ADAPTERS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen3_asr::hip {

/// LaunchTextDecodeGemv with up to three tensors as separate arguments.
/// Tensor 1 is used when `weights1` is set, tensor 2 when tensor 1 and
/// `weights2` are; a weight without its output (or the reverse) is rejected
/// like any unsupported geometry.
[[nodiscard]] bool LaunchTextDecodeGemvFlat(
    const void* weights0_bfloat16, float* output0, std::uint32_t rows0,
    const void* weights1_bfloat16, float* output1, std::uint32_t rows1,
    const void* weights2_bfloat16, float* output2, std::uint32_t rows2,
    const void* input_bfloat16, std::size_t columns, hipStream_t stream);

/// LaunchTextDecodeGemvBatched with the tensors of LaunchTextDecodeGemvFlat:
/// `batch` activation rows in, `batch` rows of each output.
[[nodiscard]] bool LaunchTextDecodeGemvBatchedFlat(
    const void* weights0_bfloat16, float* output0, std::uint32_t rows0,
    const void* weights1_bfloat16, float* output1, std::uint32_t rows1,
    const void* weights2_bfloat16, float* output2, std::uint32_t rows2,
    const void* inputs_bfloat16, std::size_t batch, std::size_t columns,
    hipStream_t stream);

/// LaunchTextQkNormRoPEBatched with the slots' caches, positions and
/// capacities as host arrays of `slots` entries.
[[nodiscard]] bool LaunchTextQkNormRoPEBatchedFlat(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim, float rope_theta,
    float epsilon, float* const* key_caches, float* const* value_caches,
    const std::uint32_t* positions, const std::uint32_t* capacities,
    std::uint32_t slots, std::uint32_t layer_index, hipStream_t stream);

/// LaunchTextAttentionBatched with the slots' caches, positions and
/// capacities as host arrays of `slots` entries.
[[nodiscard]] bool LaunchTextAttentionBatchedFlat(
    const float* query, float* out_context, void* out_context_bfloat16,
    const float* const* key_caches, const float* const* value_caches,
    const std::uint32_t* positions, const std::uint32_t* capacities,
    std::uint32_t slots, std::uint32_t layer_index, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    std::uint32_t max_sequence, hipStream_t stream);

}  // namespace gufo::models::qwen3_asr::hip

#endif  // GUFO_MODELS_QWEN3_ASR_KERNELS_ADAPTERS_HPP_
