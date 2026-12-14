// Flat launchers for the DFlash2 drafters' kernels (rocm/dflash2_kernels.hpp)
// at a drafter's widths (embd, heads, kv_heads, ff: a d2::Shape the kernels
// are compiled for, refused otherwise):
// the struct arguments (KqOut, KvStore5Args, AttnBatch, QkBatch, SelectBatch,
// TableBatch) and the pointer arrays of GemvK built from flat pointers and
// scalars that launch.toml can describe. Each adapter refuses (returns
// false, launching nothing) a geometry the kernels do not handle and
// otherwise calls the entry point with Gufo's arguments.
//
// A producer's int8 copy of its output for the next GEMV (d2::KqOut: qa, qs,
// xs) is given whole or not at all. The batched launches take the rows of
// session g at rows 8g .. 8g + 8 of one buffer (Gufo's `row(g)`), and the
// sessions' draft vocabulary tables as one buffer of kTableRows ids per
// table. Floats a list cannot carry (d2::SelectSeq's temperature, top_p,
// min_p and u) arrive as their bits.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {

bool D2RmsNorm(std::uint32_t embd, std::uint32_t heads, std::uint32_t kv_heads,
               std::uint32_t ff, const float* x, const float* w, float* out,
               __half* out16, std::uint32_t n, float eps, void* qa, float* qs,
               float* xs, hipStream_t stream);
bool D2Embed(std::uint32_t embd, std::uint32_t heads, std::uint32_t kv_heads,
             std::uint32_t ff, const void* token_embd,
             const std::int32_t* anchor, const float* mask, const float* w,
             float* x, float* h, __half* h16, std::uint32_t sessions, float eps,
             void* qa, float* qs, float* xs, hipStream_t stream);
bool D2EmbedRow(std::uint32_t embd, std::uint32_t heads, std::uint32_t kv_heads,
                std::uint32_t ff, const void* token_embd,
                const std::int32_t* id, float* x, hipStream_t stream);
/// d2::KvStore5 of `layers` (1 to 5) layers.
bool D2KvStore5(std::uint32_t embd, std::uint32_t heads, std::uint32_t kv_heads,
                std::uint32_t ff, std::uint32_t layers, const float* const* k,
                const float* const* v, const float* const* knorm,
                __half* const* kc, __half* const* vc, const std::uint32_t* cap,
                std::uint32_t ld, std::uint32_t pos0, std::uint32_t n,
                float theta, float eps, hipStream_t stream);
bool D2DynConv(std::uint32_t embd, std::uint32_t heads, std::uint32_t kv_heads,
               std::uint32_t ff, const float* x, const float* coef,
               const float* base, std::uint32_t side, float* out, __half* out16,
               std::uint32_t n, void* qa, float* qs, float* xs,
               hipStream_t stream);
bool D2ConvAddNorm(std::uint32_t embd, std::uint32_t heads,
                   std::uint32_t kv_heads, std::uint32_t ff, const float* y,
                   const float* coef, const float* base, float* x,
                   const float* w, float* h, __half* h16, std::uint32_t n,
                   float eps, void* qa, float* qs, float* xs,
                   hipStream_t stream);
bool D2Swiglu(std::uint32_t embd, std::uint32_t heads, std::uint32_t kv_heads,
              std::uint32_t ff, const float* g, const float* u, __half* out16,
              std::uint32_t n, void* qa, float* qs, float* xs,
              hipStream_t stream);
bool D2QkNormRope(std::uint32_t embd, std::uint32_t heads,
                  std::uint32_t kv_heads, std::uint32_t ff, float* q, float* k,
                  const float* qnorm, const float* knorm,
                  const std::int32_t* pos, float theta, float eps,
                  std::uint32_t sessions, hipStream_t stream);
/// d2::Attn of `count` (1 to 8) sessions: session g's block rows of q, k, v
/// (and out16) at rows 8g, its position pos[g], its context ring kc[g],
/// vc[g] of cap[g] rows from position first[g], its split workspace ws[g]
/// of nsplits[g] splits, and the int8 copy of its output as rows 8g ..
/// 8g + 8 of qa, qs, xs.
bool D2Attn(std::uint32_t embd, std::uint32_t heads, std::uint32_t kv_heads,
            std::uint32_t ff, std::uint32_t count, const float* q,
            const float* k, const float* v, const __half* const* kc,
            const __half* const* vc, const std::uint32_t* cap,
            const std::int32_t* pos, std::uint32_t window,
            const std::uint32_t* first, float* const* ws,
            const std::uint32_t* nsplits, __half* out16, void* qa, float* qs,
            float* xs, bool causal, hipStream_t stream);
/// d2::TopK; kout 16 (kTopK) or 64 (kShortlist).
bool D2TopK(const float* logits, std::uint32_t ld, std::uint32_t n,
            std::uint32_t rows, float* ws, float* vals, std::int32_t* ids,
            std::uint32_t kout, hipStream_t stream);
bool D2Rescore(std::uint32_t embd, std::uint32_t heads, std::uint32_t kv_heads,
               std::uint32_t ff, const void* head, const __half* h,
               const std::int32_t* ids, std::uint32_t rows, float* out,
               hipStream_t stream);
bool D2Top16OfList(const float* v, const std::int32_t* id, std::uint32_t rows,
                   float* vals, std::int32_t* ids, hipStream_t stream);
/// d2::RescoreTable of `count` (1 to 8) tables: table g's first
/// table_count[g] ids (tables[g * kTableRows ..]) against the hidden rows
/// row0[g] .. row0[g] + rows[g] of `hrows`.
bool D2RescoreTable(std::uint32_t embd, std::uint32_t heads,
                    std::uint32_t kv_heads, std::uint32_t ff, const void* head,
                    const __half* h, std::uint32_t count,
                    const std::int32_t* tables,
                    const std::uint32_t* table_count, const std::uint32_t* row0,
                    const std::uint32_t* rows, std::uint32_t hrows, float* out,
                    hipStream_t stream);
/// d2::Top16OfListTable over `hrows` rows with the tables of
/// D2RescoreTable.
bool D2Top16OfListTable(const float* v, const std::int32_t* id,
                        const float* tab, std::uint32_t count,
                        const std::int32_t* tables,
                        const std::uint32_t* table_count,
                        const std::uint32_t* row0, const std::uint32_t* rows,
                        std::uint32_t hrows, float* vals, std::int32_t* ids,
                        hipStream_t stream);
/// Not Gufo's: idx[i] = id[i] when 0 <= id[i] < bound, else 0, for i < n
/// (Top16OfList's ids as indices for DequantRows256; a row with fewer than
/// 16 non-NaN values has 0x7fffffff, which Gufo's gathers read unbounded).
bool D2BoundIds(const std::int32_t* id, std::uint32_t n, std::int32_t* idx,
                std::uint32_t bound, hipStream_t stream);
/// d2::Select of `count` (1 to 8) sequences of n (1 to 7) proposals each;
/// temperature, top_p, min_p and u0..u6 as f32 bits.
bool D2Select(float cap, std::uint32_t count, const float* const* vals,
              const std::int32_t* const* ids, const float* const* hid,
              const float* const* sf, const float* const* pf,
              const float* const* pa, std::int32_t* const* tokens,
              float* const* conf, std::uint32_t* const* mass,
              const std::uint32_t* n, const std::uint32_t* temperature_bits,
              const std::uint32_t* top_p_bits, const std::uint32_t* min_p_bits,
              const std::uint32_t* u0_bits, const std::uint32_t* u1_bits,
              const std::uint32_t* u2_bits, const std::uint32_t* u3_bits,
              const std::uint32_t* u4_bits, const std::uint32_t* u5_bits,
              const std::uint32_t* u6_bits, hipStream_t stream);
/// d2::GemvK of n (1 to 12) matrices of ggml type w_type (10, 12, 14) that
/// quantizes x first; xs16 (Q2_K's sums) is required for type 10.
bool D2GemvK(std::uint32_t w_type, std::uint32_t n, const void* const* w,
             const std::uint32_t* m, std::uint32_t k, const __half* x,
             float* const* y, std::uint32_t nrows, void* qa, float* qs,
             float* xs, float* xs16, bool row_invariant, hipStream_t stream);
/// d2::GemvK with `quantized`: qa, qs, xs (and xs16) already hold the input.
bool D2GemvKQuantized(std::uint32_t w_type, std::uint32_t n,
                      const void* const* w, const std::uint32_t* m,
                      std::uint32_t k, float* const* y, std::uint32_t nrows,
                      const void* qa, const float* qs, const float* xs,
                      const float* xs16, bool row_invariant,
                      hipStream_t stream);
bool D2Q8ToQ2K(const void* src, std::uint32_t rows, std::uint32_t k, void* dst,
               hipStream_t stream);
/// d2::HcMean and d2::MixedFeature of a target `hidden` wide.
bool D2HcMean(std::uint32_t hidden, const float* res, std::uint32_t row0,
              std::uint32_t n, __half* out, std::uint32_t ld,
              std::uint32_t slot, hipStream_t stream);
bool D2MixedFeature(std::uint32_t hidden, const float* mixed,
                    std::uint32_t row0, std::uint32_t n, __half* out,
                    std::uint32_t ld, std::uint32_t slot, hipStream_t stream);
/// d2::DequantRows256 of a Q4_K (12) or Q6_K (14) matrix of 256 columns.
bool D2DequantRows256(WeightType w_type, const void* w, const std::int32_t* ids,
                      std::uint32_t n, float* out, hipStream_t stream);
bool D2StoreRing(std::uint32_t embd, std::uint32_t heads,
                 std::uint32_t kv_heads, std::uint32_t ff, const __half* src,
                 __half* ring, std::uint32_t cap, std::uint32_t pos0,
                 std::uint32_t n, hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm
