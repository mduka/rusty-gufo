// Flat launchers of the MiniMax H3 DiT block kernels
// (adapters_dit.hpp): this translation unit includes Gufo's
// dit_ops.hip.hpp once, so its kernels compile here, and forwards
// every launcher to Gufo's.
#include "src/models/minimax_h3/dit_ops.hip.hpp"
#include "src/models/minimax_h3/kernels/adapters_dit.hpp"

namespace gufo::minimax_h3::flat::dit_ops {

void LaunchF32ToBf16(const float* input, std::uint16_t* output,
                     std::size_t elements, hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchF32ToBf16(input, output, elements, stream);
}

void LaunchBf16ToF32(const std::uint16_t* input, float* output,
                     std::size_t elements, hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchBf16ToF32(input, output, elements, stream);
}

void LaunchAddBiasF32(float* values, const float* bias, std::uint32_t rows,
                      std::uint32_t width, hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchAddBiasF32(values, bias, rows, width,
                                                stream);
}

void LaunchAddBiasF32ToBf16(const float* input, const float* bias,
                            std::uint16_t* output, std::uint32_t rows,
                            std::uint32_t width, hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchAddBiasF32ToBf16(input, bias, output, rows,
                                                      width, stream);
}

void LaunchFirstMismatch(const std::uint16_t* left, const std::uint16_t* right,
                         std::size_t elements, std::uint64_t* first,
                         hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchFirstMismatch(
      left, right, elements, reinterpret_cast<unsigned long long*>(first),
      stream);
}

void LaunchFillBf16Pattern(std::uint16_t* output, std::size_t elements,
                           std::uint32_t seed, hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchFillBf16Pattern(output, elements, seed,
                                                     stream);
}

void LaunchAddSubtract(const std::uint16_t* left, const std::uint16_t* right,
                       std::uint16_t* output, std::size_t elements,
                       bool subtract, hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchAddSubtract(left, right, output, elements,
                                                 subtract, stream);
}

void LaunchSilu(const std::uint16_t* input, std::uint16_t* output,
                std::size_t elements, hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchSilu(input, output, elements, stream);
}

void LaunchSiluF32(const float* input, float* output, std::size_t elements,
                   hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchSiluF32(input, output, elements, stream);
}

void LaunchAddBiasBf16(std::uint16_t* values, const std::uint16_t* bias,
                       std::uint32_t rows, std::uint32_t width,
                       hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchAddBiasBf16(values, bias, rows, width,
                                                 stream);
}

void LaunchF32Projection(const float* input, const float* weight,
                         const float* bias, float* output, std::uint32_t rows,
                         std::uint32_t input_width, std::uint32_t output_width,
                         hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchF32Projection(
      input, weight, bias, output, rows, input_width, output_width, stream);
}

void LaunchPatchProjection(const float* input, const float* weight,
                           const float* bias, std::uint16_t* output,
                           std::uint32_t rows, std::uint32_t input_width,
                           std::uint32_t output_width, hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchPatchProjection(
      input, weight, bias, output, rows, input_width, output_width, stream);
}

void LaunchFinalProjection(const std::uint16_t* input, const float* weight,
                           const float* bias, float* output, std::uint32_t rows,
                           std::uint32_t input_width,
                           std::uint32_t output_width, hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchFinalProjection(
      input, weight, bias, output, rows, input_width, output_width, stream);
}

void LaunchBf16SiluLookup(float* lookup, hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchBf16SiluLookup(lookup, stream);
}

void LaunchSwiGlu(const std::uint16_t* fused, std::uint16_t* output,
                  std::uint32_t rows, std::uint32_t width, hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchSwiGlu(fused, output, rows, width, stream);
}

void LaunchRmsNorm(const std::uint16_t* input, const std::uint16_t* weight,
                   std::uint16_t* output, std::uint32_t rows,
                   std::uint32_t width, float epsilon, hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchRmsNorm(input, weight, output, rows, width,
                                             epsilon, stream);
}

void LaunchLayerNorm(const std::uint16_t* input, const std::uint16_t* weight,
                     const std::uint16_t* bias, std::uint16_t* output,
                     std::uint32_t rows, std::uint32_t width, float epsilon,
                     hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchLayerNorm(input, weight, bias, output,
                                               rows, width, epsilon, stream);
}

void LaunchFinalAdaLn(const std::uint16_t* input, const std::uint16_t* weight,
                      const std::uint16_t* modulation,
                      std::uint32_t modulation_row, float* output,
                      std::uint32_t rows, std::uint32_t width,
                      std::uint32_t slots, std::uint32_t shift_slot,
                      std::uint32_t scale_slot, float epsilon,
                      hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchFinalAdaLn(
      input, weight, modulation, modulation_row, output, rows, width, slots,
      shift_slot, scale_slot, epsilon, stream);
}

void LaunchAdaLnSplit(const std::uint16_t* input, const std::uint16_t* weight,
                      const std::uint16_t* modulation,
                      const std::uint32_t* row_map, float* inverse,
                      std::uint16_t* output, std::uint32_t rows,
                      std::uint32_t width, std::uint32_t slots,
                      std::uint32_t shift_slot, std::uint32_t scale_slot,
                      float epsilon, hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchAdaLnSplit(
      input, weight, modulation, row_map, inverse, output, rows, width, slots,
      shift_slot, scale_slot, epsilon, stream);
}

void LaunchAttentionRmsInverse(const std::uint16_t* input, float* inverse,
                               std::uint32_t rows, std::uint32_t width,
                               float epsilon, hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchAttentionRmsInverse(
      input, inverse, rows, width, epsilon, stream);
}

void LaunchAdaLnApplyPrepared(const std::uint16_t* input,
                              const std::uint16_t* weight,
                              const std::uint16_t* modulation,
                              const std::uint32_t* row_map,
                              const float* inverse, std::uint16_t* output,
                              std::uint32_t rows, std::uint32_t width,
                              std::uint32_t slots, std::uint32_t shift_slot,
                              std::uint32_t scale_slot, hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchAdaLnApplyPrepared(
      input, weight, modulation, row_map, inverse, output, rows, width, slots,
      shift_slot, scale_slot, stream);
}

void LaunchGateRmsInverse(const std::uint16_t* residual,
                          const std::uint16_t* branch,
                          const std::uint16_t* modulation,
                          const std::uint32_t* row_map, std::uint16_t* output,
                          float* inverse, std::uint32_t rows,
                          std::uint32_t width, std::uint32_t slots,
                          std::uint32_t gate_slot, float epsilon,
                          hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchGateRmsInverse(
      residual, branch, modulation, row_map, output, inverse, rows, width,
      slots, gate_slot, epsilon, stream);
}

void LaunchGate(const std::uint16_t* residual, const std::uint16_t* branch,
                const std::uint16_t* modulation, const std::uint32_t* row_map,
                std::uint16_t* output, std::uint32_t rows, std::uint32_t width,
                std::uint32_t slots, std::uint32_t gate_slot,
                hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchGate(residual, branch, modulation, row_map,
                                          output, rows, width, slots, gate_slot,
                                          stream);
}

void LaunchGroupedQkvNormRope(
    const std::uint16_t* qkv, const std::uint16_t* query_weight,
    const std::uint16_t* key_weight, const std::uint16_t* rope_cos,
    const std::uint16_t* rope_sin, std::uint16_t* query, std::uint16_t* key,
    std::uint16_t* value, std::uint32_t sequence, std::uint32_t heads,
    std::uint32_t head_dimension, std::uint32_t rope_half, float epsilon,
    hipStream_t stream, bool head_major) {
  ::gufo::minimax_h3::dit_ops::LaunchGroupedQkvNormRope(
      qkv, query_weight, key_weight, rope_cos, rope_sin, query, key, value,
      sequence, heads, head_dimension, rope_half, epsilon, stream, head_major);
}

void LaunchHeadMajorToRowMajor(const std::uint16_t* input,
                               std::uint16_t* output, std::uint32_t sequence,
                               std::uint32_t heads, hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchHeadMajorToRowMajor(
      input, output, sequence, heads, stream);
}

void LaunchFullAttention(const std::uint16_t* query, const std::uint16_t* key,
                         const std::uint16_t* value, std::uint16_t* output,
                         std::uint32_t sequence, std::uint32_t heads,
                         std::uint32_t head_dimension, float scale,
                         hipStream_t stream, bool row_parallel) {
  ::gufo::minimax_h3::dit_ops::LaunchFullAttention(
      query, key, value, output, sequence, heads, head_dimension, scale, stream,
      row_parallel);
}

void LaunchSoftmaxScoresToBf16(float* scores, std::uint16_t* probabilities,
                               std::uint32_t sequence, std::uint32_t heads,
                               hipStream_t stream) {
  ::gufo::minimax_h3::dit_ops::LaunchSoftmaxScoresToBf16(
      scores, probabilities, sequence, heads, stream);
}

}  // namespace gufo::minimax_h3::flat::dit_ops
