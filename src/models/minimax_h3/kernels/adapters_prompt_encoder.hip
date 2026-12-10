// Flat launchers of the MiniMax H3 prompt encoder kernels
// (adapters_prompt_encoder.hpp): this translation unit includes Gufo's
// prompt_encoder_ops.hip.hpp once, so its kernels compile here, and forwards
// every launcher to Gufo's.
#include "src/models/minimax_h3/kernels/adapters_prompt_encoder.hpp"
#include "src/models/minimax_h3/prompt_encoder_ops.hip.hpp"

namespace gufo::minimax_h3::flat::ops {

void LaunchEmbedding(const std::uint16_t* weight,
                     const std::uint32_t* token_ids, std::uint16_t* output,
                     std::uint32_t tokens, std::uint32_t vocabulary,
                     std::uint32_t width, hipStream_t stream) {
  ::gufo::minimax_h3::ops::LaunchEmbedding(weight, token_ids, output, tokens,
                                           vocabulary, width, stream);
}

void LaunchRmsNorm(const std::uint16_t* input, const std::uint16_t* weight,
                   std::uint16_t* output, std::uint32_t rows,
                   std::uint32_t width, float epsilon, hipStream_t stream) {
  ::gufo::minimax_h3::ops::LaunchRmsNorm(input, weight, output, rows, width,
                                         epsilon, stream);
}

void LaunchHeadRmsNorm(std::uint16_t* tensor, const std::uint16_t* weight,
                       std::uint32_t sequence, std::uint32_t heads,
                       std::uint32_t head_dimension, float epsilon,
                       hipStream_t stream) {
  ::gufo::minimax_h3::ops::LaunchHeadRmsNorm(tensor, weight, sequence, heads,
                                             head_dimension, epsilon, stream);
}

void LaunchPrepareRope(float* cosine, float* sine, std::uint32_t sequence,
                       std::uint32_t head_dimension, float theta,
                       hipStream_t stream) {
  ::gufo::minimax_h3::ops::LaunchPrepareRope(cosine, sine, sequence,
                                             head_dimension, theta, stream);
}

void LaunchRope(std::uint16_t* query, std::uint16_t* key, const float* cosine,
                const float* sine, std::uint32_t sequence,
                std::uint32_t query_heads, std::uint32_t key_value_heads,
                std::uint32_t head_dimension, hipStream_t stream) {
  ::gufo::minimax_h3::ops::LaunchRope(query, key, cosine, sine, sequence,
                                      query_heads, key_value_heads,
                                      head_dimension, stream);
}

void LaunchCausalGqa(const std::uint16_t* query, const std::uint16_t* key,
                     const std::uint16_t* value, std::uint16_t* output,
                     std::uint32_t sequence, std::uint32_t query_heads,
                     std::uint32_t key_value_heads,
                     std::uint32_t head_dimension, float scale,
                     hipStream_t stream) {
  ::gufo::minimax_h3::ops::LaunchCausalGqa(query, key, value, output, sequence,
                                           query_heads, key_value_heads,
                                           head_dimension, scale, stream);
}

void LaunchAdd(const std::uint16_t* left, const std::uint16_t* right,
               std::uint16_t* output, std::size_t elements,
               hipStream_t stream) {
  ::gufo::minimax_h3::ops::LaunchAdd(left, right, output, elements, stream);
}

void LaunchSwiGlu(const std::uint16_t* gate, const std::uint16_t* up,
                  std::uint16_t* output, std::size_t elements,
                  hipStream_t stream) {
  ::gufo::minimax_h3::ops::LaunchSwiGlu(gate, up, output, elements, stream);
}

void LaunchPrepareRopeMulti(float* cosine, float* sine,
                            const std::int32_t* positions,
                            std::uint32_t sequence,
                            std::uint32_t head_dimension, float theta,
                            hipStream_t stream) {
  ::gufo::minimax_h3::ops::LaunchPrepareRopeMulti(
      cosine, sine, positions, sequence, head_dimension, theta, stream);
}

void LaunchReplaceRows(const std::uint32_t* rows, const std::uint16_t* source,
                       std::uint16_t* matrix, std::uint32_t row_count,
                       std::uint32_t width, hipStream_t stream) {
  ::gufo::minimax_h3::ops::LaunchReplaceRows(rows, source, matrix, row_count,
                                             width, stream);
}

void LaunchAddRows(const std::uint32_t* rows, const std::uint16_t* source,
                   std::uint16_t* matrix, std::uint32_t row_count,
                   std::uint32_t width, hipStream_t stream) {
  ::gufo::minimax_h3::ops::LaunchAddRows(rows, source, matrix, row_count, width,
                                         stream);
}

}  // namespace gufo::minimax_h3::flat::ops
