// Flat launchers of the MiniMax H3 prompt encoder kernels: Gufo v0.40.0's
// src/models/minimax_h3/prompt_encoder_ops.hip.hpp defines them as `static
// __global__` kernels behind `inline` launchers, which would compile into the
// generated shim's translation unit (no code-object anchor). These out-of-line
// launchers in adapters_prompt_encoder.hip, the one translation unit that
// includes the header, forward to Gufo's with the same parameters, so the
// kernels launch with Gufo's grids. Fixes belong to WP2 (prompt and vision).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::minimax_h3::flat::ops {

void LaunchEmbedding(const std::uint16_t* weight,
                     const std::uint32_t* token_ids, std::uint16_t* output,
                     std::uint32_t tokens, std::uint32_t vocabulary,
                     std::uint32_t width, hipStream_t stream);
void LaunchRmsNorm(const std::uint16_t* input, const std::uint16_t* weight,
                   std::uint16_t* output, std::uint32_t rows,
                   std::uint32_t width, float epsilon, hipStream_t stream);
void LaunchHeadRmsNorm(std::uint16_t* tensor, const std::uint16_t* weight,
                       std::uint32_t sequence, std::uint32_t heads,
                       std::uint32_t head_dimension, float epsilon,
                       hipStream_t stream);
void LaunchPrepareRope(float* cosine, float* sine, std::uint32_t sequence,
                       std::uint32_t head_dimension, float theta,
                       hipStream_t stream);
void LaunchRope(std::uint16_t* query, std::uint16_t* key, const float* cosine,
                const float* sine, std::uint32_t sequence,
                std::uint32_t query_heads, std::uint32_t key_value_heads,
                std::uint32_t head_dimension, hipStream_t stream);
void LaunchCausalGqa(const std::uint16_t* query, const std::uint16_t* key,
                     const std::uint16_t* value, std::uint16_t* output,
                     std::uint32_t sequence, std::uint32_t query_heads,
                     std::uint32_t key_value_heads,
                     std::uint32_t head_dimension, float scale,
                     hipStream_t stream);
void LaunchAdd(const std::uint16_t* left, const std::uint16_t* right,
               std::uint16_t* output, std::size_t elements, hipStream_t stream);
void LaunchSwiGlu(const std::uint16_t* gate, const std::uint16_t* up,
                  std::uint16_t* output, std::size_t elements,
                  hipStream_t stream);
void LaunchPrepareRopeMulti(float* cosine, float* sine,
                            const std::int32_t* positions,
                            std::uint32_t sequence,
                            std::uint32_t head_dimension, float theta,
                            hipStream_t stream);
void LaunchReplaceRows(const std::uint32_t* rows, const std::uint16_t* source,
                       std::uint16_t* matrix, std::uint32_t row_count,
                       std::uint32_t width, hipStream_t stream);
void LaunchAddRows(const std::uint32_t* rows, const std::uint16_t* source,
                   std::uint16_t* matrix, std::uint32_t row_count,
                   std::uint32_t width, hipStream_t stream);

}  // namespace gufo::minimax_h3::flat::ops
