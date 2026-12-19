// Flat forms of Qwen3.8-Flash-Next's Qwen4expOps entries
// (rocm/model_ops.hip.cpp) for the Rust launcher contract
// (docs/development/DESIGN.md, "launch.toml"): the HcFusedMix struct built from
// flat operands. Each adapter forwards after checking what its entry assumes;
// it belongs to the trusted base like the launchers themselves.

#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ADAPTERS_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ADAPTERS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen38_flash_next::rocm {

/// HcMixQ8Fused over flat operands, with one inject buffer: the combine
/// reads its `inject_parts` partials per logit and, given `inject_w`, the
/// mixer writes its HcInjectParts(hidden) partials over them (every combine
/// row has finished reading by then). False, launching nothing, when `state`
/// holds fewer than the table's hc_mix_q8_fused_state_bytes() or its
/// hc_mix_q8_fused declines (another geometry than this model's).
/// `steer_v`, `steer_coefficient` and `steer_ablate` are the steering term
/// of block_out's write (HcFusedMix::steer, Gufo #2070): the combine applies
/// it to the row as it reads it; a null direction leaves it unsteered.
[[nodiscard]] bool HcMixQ8FusedRows(
    const void* down, const void* up, float* res, const float* block_out,
    float* inject, std::uint32_t inject_parts, const float* gamma, float* xn,
    void* xn_q8, float* lo, void* lo_q8, std::uint32_t lo_q8_cols,
    const float* inject_w, float* mixed, void* mixed_q8, std::uint32_t hidden,
    std::uint32_t streams, std::uint32_t rank, float eps, float scale,
    const void* next, std::size_t next_bytes, std::uint32_t* state,
    std::size_t state_words, std::uint32_t n_tokens, const float* steer_v,
    float steer_coefficient, bool steer_ablate, hipStream_t stream);

/// HcMixQ8FusedRows that first runs the MoE epilogue into `block_out`
/// (HcFusedMix::moe_out, at most 10 slots), which the combine then reads;
/// the steering term is the MoE write's.
/// `next` (optional, `next_bytes`) is HcFusedMix::next, dropped unless
/// 16-byte aligned and a multiple of 16 bytes; HcMixQ8FusedRows takes it
/// too.
[[nodiscard]] bool HcMixQ8FusedMoeRows(
    const void* down, const void* up, float* res, float* block_out,
    float* inject, std::uint32_t inject_parts, const float* gamma, float* xn,
    void* xn_q8, float* lo, void* lo_q8, std::uint32_t lo_q8_cols,
    const float* inject_w, float* mixed, void* mixed_q8, std::uint32_t hidden,
    std::uint32_t streams, std::uint32_t rank, float eps, float scale,
    const void* next, std::size_t next_bytes, const float* moe_out,
    const float* moe_weights, const float* moe_shared, const float* moe_gate,
    std::uint32_t moe_gate_stride, std::uint32_t moe_k, std::uint32_t* state,
    std::size_t state_words, std::uint32_t n_tokens, const float* steer_v,
    float steer_coefficient, bool steer_ablate, hipStream_t stream);

}  // namespace gufo::models::qwen38_flash_next::rocm

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ADAPTERS_HPP_
