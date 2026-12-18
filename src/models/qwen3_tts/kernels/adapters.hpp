// Flat forms of Qwen3-TTS launchers whose signatures the Rust launcher
// contract cannot describe directly (docs/development/DESIGN.md,
// "launch.toml"): an array of structs, an enum class, a device array of
// table pointers, device memory of a struct and a double, a struct of
// per-slot cache pointers passed by value, and BF16 bits as uint16 pointers.
// Each adapter only forwards; it belongs to the trusted base like the
// launchers.

#ifndef GUFO_MODELS_QWEN3_TTS_KERNELS_ADAPTERS_HPP_
#define GUFO_MODELS_QWEN3_TTS_KERNELS_ADAPTERS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen3_tts::hip {

/// LaunchBfloat16GemvGrouped over two or three projections given as separate
/// pointers; `weights2`/`output2` are null for two groups.
[[nodiscard]] bool LaunchBfloat16GemvGroupedFlat(
    const void* weights0, float* output0, std::size_t rows0,
    const void* weights1, float* output1, std::size_t rows1,
    const void* weights2, float* output2, std::size_t rows2,
    const void* inputs_bfloat16, std::size_t batch, std::size_t columns,
    hipStream_t stream);

/// LaunchEncoderConv1dIm2Col with the padding mode as its integer value.
void LaunchEncoderConv1dIm2ColFlat(
    const float* input, float* columns, std::size_t input_length,
    std::size_t input_channels, std::size_t output_length, std::size_t kernel,
    std::size_t stride, std::size_t dilation, std::size_t left_padding,
    std::uint32_t padding_mode, hipStream_t stream);

/// LaunchBatchedCodecEmbeddingSum with the table pointers as a host list:
/// they are copied into `device_tables` (one pointer per group, stream
/// ordered) before the launch reads them there. `per_frame_text` reads one
/// text row per frame instead of one for all.
void LaunchBatchedCodecEmbeddingSumList(
    const void* const* embedding_tables_bfloat16, void* device_tables,
    const std::uint32_t* codes, const float* text_embedding, float* output,
    std::size_t frames, std::size_t groups, std::size_t hidden_size,
    bool per_frame_text, hipStream_t stream);

/// LaunchBfloat16QkNormRoPEBatched with the `BatchedSlotAttentionArgs` as
/// host lists of `slots` caches, positions and capacities; declines more
/// slots than the arguments hold.
[[nodiscard]] bool LaunchBfloat16QkNormRoPEBatchedList(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, float* const* key_caches,
    float* const* value_caches, const std::uint32_t* positions,
    const std::uint32_t* capacities, std::uint32_t slots,
    std::uint32_t tokens_per_slot, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim, float rope_theta,
    float epsilon, std::uint32_t layer_index, hipStream_t stream);

/// LaunchBfloat16AttentionBatched with the `BatchedSlotAttentionArgs` as
/// host lists of `slots` caches, positions and capacities.
void LaunchBfloat16AttentionBatchedList(
    const float* query, void* output_bfloat16, const float* const* key_caches,
    const float* const* value_caches, const std::uint32_t* positions,
    const std::uint32_t* capacities, std::uint32_t slots,
    std::uint32_t tokens_per_slot, std::size_t layer, std::size_t heads,
    std::size_t kv_heads, std::size_t head_dim, hipStream_t stream);

/// LaunchSamplePredictorToken with the `PredictorSampleParams` as four
/// 32-bit words (top_k, the bits of top_p and temperature, sample) and the
/// uniform draw as the 64 bits of a double, both in device memory.
[[nodiscard]] bool LaunchSamplePredictorTokenFlat(
    const float* logits, std::uint32_t vocab_size, bool round_bfloat16,
    const std::uint32_t* params, const std::uint64_t* uniform,
    std::uint32_t* out_code, std::uint32_t* nonfinite_flag, hipStream_t stream);

/// LaunchSaveKvPrefixBf16 with the BF16 snapshots as untyped pointers.
void LaunchSaveKvPrefixBf16Flat(const float* key_cache,
                                const float* value_cache, void* snapshot_key,
                                void* snapshot_value, std::size_t total_heads,
                                std::size_t capacity, std::size_t tokens,
                                std::size_t head_dim, hipStream_t stream);

/// LaunchRestoreKvPrefixBf16 with the BF16 snapshots as untyped pointers.
void LaunchRestoreKvPrefixBf16Flat(const void* snapshot_key,
                                   const void* snapshot_value, float* key_cache,
                                   float* value_cache, std::size_t total_heads,
                                   std::size_t capacity,
                                   std::size_t snapshot_tokens,
                                   std::size_t copy_tokens,
                                   std::size_t head_dim, hipStream_t stream);

}  // namespace gufo::models::qwen3_tts::hip

#endif  // GUFO_MODELS_QWEN3_TTS_KERNELS_ADAPTERS_HPP_
