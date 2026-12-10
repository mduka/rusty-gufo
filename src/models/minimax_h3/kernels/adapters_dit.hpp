// Flat launchers of the MiniMax H3 DiT block kernels: Gufo v0.40.0's
// src/models/minimax_h3/dit_ops.hip.hpp defines them as `static __global__`
// kernels behind `inline` launchers, which would compile into the generated
// shim's translation unit (no code-object anchor). These out-of-line
// launchers in adapters_dit.hip, the one translation unit that includes
// the header, forward to Gufo's with the same parameters, so the kernels
// launch with Gufo's grids. Fixes belong to WP3 (DiT block).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::minimax_h3::flat::dit_ops {

void LaunchF32ToBf16(const float* input, std::uint16_t* output,
                     std::size_t elements, hipStream_t stream);
void LaunchBf16ToF32(const std::uint16_t* input, float* output,
                     std::size_t elements, hipStream_t stream);
void LaunchAddBiasF32(float* values, const float* bias, std::uint32_t rows,
                      std::uint32_t width, hipStream_t stream);
void LaunchAddBiasF32ToBf16(const float* input, const float* bias,
                            std::uint16_t* output, std::uint32_t rows,
                            std::uint32_t width, hipStream_t stream);
void LaunchFirstMismatch(const std::uint16_t* left, const std::uint16_t* right,
                         std::size_t elements, std::uint64_t* first,
                         hipStream_t stream);
void LaunchFillBf16Pattern(std::uint16_t* output, std::size_t elements,
                           std::uint32_t seed, hipStream_t stream);
void LaunchAddSubtract(const std::uint16_t* left, const std::uint16_t* right,
                       std::uint16_t* output, std::size_t elements,
                       bool subtract, hipStream_t stream);
void LaunchSilu(const std::uint16_t* input, std::uint16_t* output,
                std::size_t elements, hipStream_t stream);
void LaunchSiluF32(const float* input, float* output, std::size_t elements,
                   hipStream_t stream);
void LaunchAddBiasBf16(std::uint16_t* values, const std::uint16_t* bias,
                       std::uint32_t rows, std::uint32_t width,
                       hipStream_t stream);
void LaunchF32Projection(const float* input, const float* weight,
                         const float* bias, float* output, std::uint32_t rows,
                         std::uint32_t input_width, std::uint32_t output_width,
                         hipStream_t stream);
void LaunchPatchProjection(const float* input, const float* weight,
                           const float* bias, std::uint16_t* output,
                           std::uint32_t rows, std::uint32_t input_width,
                           std::uint32_t output_width, hipStream_t stream);
void LaunchFinalProjection(const std::uint16_t* input, const float* weight,
                           const float* bias, float* output, std::uint32_t rows,
                           std::uint32_t input_width,
                           std::uint32_t output_width, hipStream_t stream);
void LaunchBf16SiluLookup(float* lookup, hipStream_t stream);
void LaunchSwiGlu(const std::uint16_t* fused, std::uint16_t* output,
                  std::uint32_t rows, std::uint32_t width, hipStream_t stream);
void LaunchRmsNorm(const std::uint16_t* input, const std::uint16_t* weight,
                   std::uint16_t* output, std::uint32_t rows,
                   std::uint32_t width, float epsilon, hipStream_t stream);
void LaunchLayerNorm(const std::uint16_t* input, const std::uint16_t* weight,
                     const std::uint16_t* bias, std::uint16_t* output,
                     std::uint32_t rows, std::uint32_t width, float epsilon,
                     hipStream_t stream);
void LaunchFinalAdaLn(const std::uint16_t* input, const std::uint16_t* weight,
                      const std::uint16_t* modulation,
                      std::uint32_t modulation_row, float* output,
                      std::uint32_t rows, std::uint32_t width,
                      std::uint32_t slots, std::uint32_t shift_slot,
                      std::uint32_t scale_slot, float epsilon,
                      hipStream_t stream);
void LaunchAdaLnSplit(const std::uint16_t* input, const std::uint16_t* weight,
                      const std::uint16_t* modulation,
                      const std::uint32_t* row_map, float* inverse,
                      std::uint16_t* output, std::uint32_t rows,
                      std::uint32_t width, std::uint32_t slots,
                      std::uint32_t shift_slot, std::uint32_t scale_slot,
                      float epsilon, hipStream_t stream);
void LaunchAttentionRmsInverse(const std::uint16_t* input, float* inverse,
                               std::uint32_t rows, std::uint32_t width,
                               float epsilon, hipStream_t stream);
void LaunchAdaLnApplyPrepared(const std::uint16_t* input,
                              const std::uint16_t* weight,
                              const std::uint16_t* modulation,
                              const std::uint32_t* row_map,
                              const float* inverse, std::uint16_t* output,
                              std::uint32_t rows, std::uint32_t width,
                              std::uint32_t slots, std::uint32_t shift_slot,
                              std::uint32_t scale_slot, hipStream_t stream);
void LaunchGateRmsInverse(const std::uint16_t* residual,
                          const std::uint16_t* branch,
                          const std::uint16_t* modulation,
                          const std::uint32_t* row_map, std::uint16_t* output,
                          float* inverse, std::uint32_t rows,
                          std::uint32_t width, std::uint32_t slots,
                          std::uint32_t gate_slot, float epsilon,
                          hipStream_t stream);
void LaunchGate(const std::uint16_t* residual, const std::uint16_t* branch,
                const std::uint16_t* modulation, const std::uint32_t* row_map,
                std::uint16_t* output, std::uint32_t rows, std::uint32_t width,
                std::uint32_t slots, std::uint32_t gate_slot,
                hipStream_t stream);
void LaunchGroupedQkvNormRope(
    const std::uint16_t* qkv, const std::uint16_t* query_weight,
    const std::uint16_t* key_weight, const std::uint16_t* rope_cos,
    const std::uint16_t* rope_sin, std::uint16_t* query, std::uint16_t* key,
    std::uint16_t* value, std::uint32_t sequence, std::uint32_t heads,
    std::uint32_t head_dimension, std::uint32_t rope_half, float epsilon,
    hipStream_t stream, bool head_major);
void LaunchHeadMajorToRowMajor(const std::uint16_t* input,
                               std::uint16_t* output, std::uint32_t sequence,
                               std::uint32_t heads, hipStream_t stream);
void LaunchFullAttention(const std::uint16_t* query, const std::uint16_t* key,
                         const std::uint16_t* value, std::uint16_t* output,
                         std::uint32_t sequence, std::uint32_t heads,
                         std::uint32_t head_dimension, float scale,
                         hipStream_t stream, bool row_parallel);
void LaunchSoftmaxScoresToBf16(float* scores, std::uint16_t* probabilities,
                               std::uint32_t sequence, std::uint32_t heads,
                               hipStream_t stream);

}  // namespace gufo::minimax_h3::flat::dit_ops
