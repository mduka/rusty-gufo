#include <cstddef>
#include <cstdint>

#include "src/families/qwen/qwen4exp_kernels/hc_mix.hpp"
#include "src/models/qwen38_flash_next/kernels/adapters.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/model_ops.hpp"

namespace gufo::models::qwen38_flash_next::rocm {
namespace {

using qwen4exp::rocm::HcFusedMix;

/// HcFusedMix::next when the kernel can load it in 16-byte words; it only
/// warms the cache, so another range is left out.
void SetMixNext(HcFusedMix* mix, const void* next, std::size_t bytes) {
  if (next != nullptr && bytes != 0 &&
      reinterpret_cast<std::uintptr_t>(next) % 16 == 0 && bytes % 16 == 0) {
    mix->next = next;
    mix->next_bytes = bytes;
  }
}

}  // namespace

bool HcMixQ8FusedRows(const void* down, const void* up, float* res,
                      const float* block_out, float* inject,
                      std::uint32_t inject_parts, const float* gamma, float* xn,
                      void* xn_q8, float* lo, void* lo_q8,
                      std::uint32_t lo_q8_cols, const float* inject_w,
                      float* mixed, void* mixed_q8, std::uint32_t hidden,
                      std::uint32_t streams, std::uint32_t rank, float eps,
                      float scale, const void* next, std::size_t next_bytes,
                      std::uint32_t* state, std::size_t state_words,
                      std::uint32_t n_tokens, const float* steer_v,
                      float steer_coefficient, bool steer_ablate,
                      hipStream_t stream) {
  if (state_words * sizeof(std::uint32_t) <
      Ops().hc_mix_q8_fused_state_bytes()) {
    return false;
  }
  HcFusedMix mix{
      down,     up,           res,      block_out,
      inject,   inject_parts, gamma,    xn,
      xn_q8,    lo,           lo_q8,    lo_q8_cols,
      inject_w, mixed,        mixed_q8, inject_w != nullptr ? inject : nullptr,
      hidden,   streams,      rank,     eps,
      scale};
  SetMixNext(&mix, next, next_bytes);
  mix.steer = {steer_v, steer_coefficient, steer_ablate};
  return Ops().hc_mix_q8_fused(state, mix, n_tokens, stream);
}

bool HcMixQ8FusedMoeRows(
    const void* down, const void* up, float* res, float* block_out,
    float* inject, std::uint32_t inject_parts, const float* gamma, float* xn,
    void* xn_q8, float* lo, void* lo_q8, std::uint32_t lo_q8_cols,
    const float* inject_w, float* mixed, void* mixed_q8, std::uint32_t hidden,
    std::uint32_t streams, std::uint32_t rank, float eps, float scale,
    const void* next, std::size_t next_bytes, const float* moe_out,
    const float* moe_weights, const float* moe_shared, const float* moe_gate,
    std::uint32_t moe_gate_stride, std::uint32_t moe_k, std::uint32_t* state,
    std::size_t state_words, std::uint32_t n_tokens, const float* steer_v,
    float steer_coefficient, bool steer_ablate, hipStream_t stream) {
  if (state_words * sizeof(std::uint32_t) <
      Ops().hc_mix_q8_fused_state_bytes()) {
    return false;
  }
  HcFusedMix mix{
      down,     up,           res,      block_out,
      inject,   inject_parts, gamma,    xn,
      xn_q8,    lo,           lo_q8,    lo_q8_cols,
      inject_w, mixed,        mixed_q8, inject_w != nullptr ? inject : nullptr,
      hidden,   streams,      rank,     eps,
      scale};
  SetMixNext(&mix, next, next_bytes);
  mix.steer = {steer_v, steer_coefficient, steer_ablate};
  mix.moe_out = moe_out;
  mix.moe_block_out = block_out;
  mix.moe_weights = moe_weights;
  mix.moe_shared = moe_shared;
  mix.moe_gate = moe_gate;
  mix.moe_gate_stride = moe_gate_stride;
  mix.moe_k = moe_k;
  return Ops().hc_mix_q8_fused(state, mix, n_tokens, stream);
}

}  // namespace gufo::models::qwen38_flash_next::rocm
