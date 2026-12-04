// Flat launchers for the Inkling 2 Mini drafters' kernels (hip/dspark.hpp,
// hip/dflash2.hpp) and fast::GemmDenseK: the struct arguments (MixArgs,
// KvStoreArgs, AttnArgs, MarkovArgs, LrBatch, KvStore5Args, SelectBatch,
// QuantOut, KqOut) and the pointer arrays of Gemv8N, Gemv8NQ and GemvK built
// from flat pointers and scalars that launch.toml can describe. Each adapter
// refuses (returns false, launching nothing) a geometry the kernels do not
// handle and otherwise calls the entry point with Gufo's arguments.
//
// A producer's int8 copy of its output for the next GEMV (dsp::QuantOut:
// qa, qs from row0; d2::KqOut: qa, qs, xs) is given whole or not at all.
// Floats a list cannot carry (d2::SelectSeq's temperature, min_p and u)
// arrive as their bits.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::inkling2::flat {

// --- hip/dspark.hpp: the DSpark drafter --------------------------------------

/// dsp::Mix of n feature rows with alpha[j][i] = alpha<j><i>; out16's three
/// layers sit ld16 rows apart (Gufo's ld16 0 is ld16 = n).
bool DspMix(const float* feat, float alpha00, float alpha01, float alpha02,
            float alpha03, float alpha10, float alpha11, float alpha12,
            float alpha13, float alpha20, float alpha21, float alpha22,
            float alpha23, float alpha30, float alpha31, float alpha32,
            float alpha33, const float* w0, const float* w1, const float* w2,
            const float* w3, float* out, void* out16, std::uint32_t n,
            float eps, std::uint32_t ld16, hipStream_t stream);
/// dsp::KvStore of n context rows from position pos0.
bool DspKvStore(const float* k, const float* v, std::uint32_t ldk,
                std::uint32_t ldv, const float* knorm, void* kc, void* vc,
                std::uint32_t cap, std::uint32_t pos0, std::uint32_t n,
                float theta, float eps, hipStream_t stream);
/// dsp::Embed of one block, with its optional Q8 copy from row0.
bool DspEmbed(const void* token_embd, const float* tok_norm,
              const std::int32_t* anchor, const float* mask, const float* w,
              float* x, float* h, void* h16, float eps, void* qa, float* qs,
              std::uint32_t row0, hipStream_t stream);
void DspQkNormRope(float* q, float* k, const float* qnorm, const float* knorm,
                   const std::int32_t* pos, float theta, float eps,
                   hipStream_t stream);
/// dsp::Attn of one block in nsplits splits, with its optional Q8 copy.
bool DspAttn(const float* q, const float* k, const float* v, const void* kc,
             const void* vc, std::uint32_t cap, const std::int32_t* pos,
             std::uint32_t window, std::uint32_t first, float* ws, void* out16,
             std::uint32_t nsplits, void* qa, float* qs, std::uint32_t row0,
             hipStream_t stream);
bool DspAddNorm(float* x, const float* y, const float* w, float* h, void* h16,
                std::uint32_t n, float eps, void* qa, float* qs,
                std::uint32_t row0, hipStream_t stream);
bool DspSwiglu(const float* g, const float* u, void* out16, std::uint32_t n,
               void* qa, float* qs, std::uint32_t row0, hipStream_t stream);
bool DspMarkovStep(const void* w1, const void* wj, const float* bj,
                   const float* h, const float* f, float* state, float* joint,
                   const std::int32_t* prev, std::uint32_t row,
                   hipStream_t stream);
/// dsp::LrLogits8Batch of `count` sessions; acc[s] may be null.
bool DspLrLogits8Batch(const void* pt, const float* ps, const float* cb,
                       const float* const* base, const float* const* lat,
                       float* const* out, float* const* acc,
                       std::uint32_t count, std::uint32_t n,
                       hipStream_t stream);
bool DspQuantPtBf16(const void* src, std::uint32_t n, void* q, float* scale,
                    hipStream_t stream);
bool DspRowNormSqBf16(const void* src, std::uint32_t rows, float* out,
                      hipStream_t stream);
/// dsp::Argmax; map null: the index itself.
bool DspArgmax(const float* logits, std::uint32_t n, const std::int32_t* map,
               float* ws, std::int32_t* tokens, std::uint32_t row,
               std::int32_t* prev, float* conf, hipStream_t stream);
bool DspGemv8(const void* w, std::uint32_t m, std::uint32_t k, const void* x,
              float* y, std::uint32_t nrows, void* qa, float* qs,
              hipStream_t stream);
bool DspQuantQ8(const void* x, std::uint32_t nrows, std::uint32_t k, void* qa,
                float* qs, hipStream_t stream);
/// dsp::Gemv8NQ of n (1 to 3) Q8_0 matrices.
bool DspGemv8NQ(std::uint32_t n, const void* const* w, const std::uint32_t* m,
                std::uint32_t k, float* const* y, std::uint32_t nrows,
                const void* qa, const float* qs, hipStream_t stream);
bool DspSketchGemvQ(const void* sketch, std::uint32_t m, float* y,
                    std::uint32_t nrows, const void* qa, const float* qs,
                    hipStream_t stream);
/// dsp::Gemv8N of n (1 to 3) Q8_0 matrices.
bool DspGemv8N(std::uint32_t n, const void* const* w, const std::uint32_t* m,
               std::uint32_t k, const void* x, float* const* y,
               std::uint32_t nrows, void* qa, float* qs, hipStream_t stream);
/// dsp::BuildSketch2: allocates its scratch and synchronizes the stream.
bool DspBuildSketch2(const void* q8, std::uint32_t m, void* out,
                     hipStream_t stream);
bool DspSketchGemv(const void* sketch, std::uint32_t m, const void* x, float* y,
                   std::uint32_t nrows, void* qa, float* qs,
                   hipStream_t stream);
/// dsp::RescoreArgmax; map null: the index itself.
bool DspRescoreArgmax(float* logits, std::uint32_t n, const void* head,
                      std::uint32_t row, const void* qa, const float* qs,
                      const float* lra, const float* ps, const float* cb,
                      float margin, float* wsm, const std::int32_t* map,
                      float* ws, std::int32_t* tokens, std::uint32_t slot,
                      std::int32_t* prev, float* conf, hipStream_t stream);
bool DspCoupledSample(const float* logits, std::uint32_t n,
                      const std::int32_t* map, float softcap, float temperature,
                      float min_p, float u, float* ws, std::int32_t* tokens,
                      std::uint32_t row, std::int32_t* prev, float* conf,
                      hipStream_t stream);
bool DspToHalf(const float* src, std::size_t n, void* dst, hipStream_t stream);
bool DspGatherQ8Rows(const void* src, const std::int32_t* ids, std::uint32_t n,
                     void* dst, hipStream_t stream);

// --- hip/dflash2.hpp: the DFlash2 drafter ------------------------------------

bool D2RmsNorm(const float* x, const float* w, float* out, void* out16,
               std::uint32_t n, float eps, void* qa, float* qs, float* xs,
               hipStream_t stream);
bool D2Embed(const void* token_embd, const float* tok_norm,
             const std::int32_t* anchor, const float* mask, const float* w,
             float* x, float* h, void* h16, std::uint32_t sessions, float eps,
             void* qa, float* qs, float* xs, hipStream_t stream);
bool D2QuantF32(const float* x, std::uint32_t n, std::uint32_t k, void* qa,
                float* qs, float* xs, std::uint32_t row0, hipStream_t stream);
/// d2::KvStore5 of `layers` (1 to 5) layers.
bool D2KvStore5(std::uint32_t layers, const float* const* k,
                const float* const* v, const float* const* knorm,
                void* const* kc, void* const* vc, const std::uint32_t* cap,
                std::uint32_t ld, std::uint32_t pos0, std::uint32_t n,
                float theta, float eps, hipStream_t stream);
bool D2DynConv(const float* x, const float* coef, const float* base,
               std::uint32_t side, float* out, void* out16, std::uint32_t n,
               void* qa, float* qs, float* xs, hipStream_t stream);
bool D2ConvAddNorm(const float* y, const float* coef, const float* base,
                   float* x, const float* w, float* h, void* h16,
                   std::uint32_t n, float eps, void* qa, float* qs, float* xs,
                   hipStream_t stream);
bool D2Swiglu(const float* g, const float* u, void* out16, std::uint32_t n,
              void* qa, float* qs, float* xs, hipStream_t stream);
void D2QkNormRope(float* q, float* k, const float* qnorm, const float* knorm,
                  const std::int32_t* pos, float theta, float eps,
                  hipStream_t stream);
bool D2Attn(const float* q, const float* k, const float* v, const void* kc,
            const void* vc, std::uint32_t cap, const std::int32_t* pos,
            std::uint32_t window, std::uint32_t first, float* ws, void* out16,
            std::uint32_t nsplits, void* qa, float* qs, float* xs,
            std::uint32_t row0, hipStream_t stream);
/// d2::TopK; kout 16 (kTopK) or 64 (kShortlist).
bool D2TopK(const float* logits, std::uint32_t ld, std::uint32_t n,
            std::uint32_t rows, float* ws, float* vals, std::int32_t* ids,
            std::uint32_t kout, hipStream_t stream);
bool D2Rescore(const void* head, const void* h, const std::int32_t* ids,
               std::uint32_t rows, float* out, hipStream_t stream);
bool D2Top16OfList(const float* v, const std::int32_t* id, std::uint32_t rows,
                   float* vals, std::int32_t* ids, hipStream_t stream);
/// Not Gufo's: idx[i] = id[i] when 0 <= id[i] < bound, else 0, for i < n
/// (Top16OfList's ids as indices for EmbedRows; a row with fewer than 16
/// non-NaN values has 0x7fffffff, which Gufo's EmbedRows reads unbounded).
bool D2BoundIds(const std::int32_t* id, std::uint32_t n, std::int32_t* idx,
                std::uint32_t bound, hipStream_t stream);
/// d2::Select of `count` (1 to 8) sequences of n (1 to 7) proposals each;
/// temperature, min_p and u0..u6 as f32 bits.
bool D2Select(float cap, std::uint32_t count, const float* const* vals,
              const std::int32_t* const* ids, const float* const* hid,
              const float* const* sf, const float* const* pf,
              const float* const* pa, std::int32_t* const* tokens,
              float* const* conf, const std::uint32_t* n,
              const std::uint32_t* temperature_bits,
              const std::uint32_t* min_p_bits, const std::uint32_t* u0_bits,
              const std::uint32_t* u1_bits, const std::uint32_t* u2_bits,
              const std::uint32_t* u3_bits, const std::uint32_t* u4_bits,
              const std::uint32_t* u5_bits, const std::uint32_t* u6_bits,
              hipStream_t stream);
/// d2::GemvK of n (1 to 12) matrices of ggml type w_type (10, 12, 14) that
/// quantizes x first; xs16 (Q2_K's sums) is required for type 10.
bool D2GemvK(std::uint32_t w_type, std::uint32_t n, const void* const* w,
             const std::uint32_t* m, std::uint32_t k, const void* x,
             float* const* y, std::uint32_t nrows, void* qa, float* qs,
             float* xs, float* xs16, hipStream_t stream);
/// d2::GemvK with `quantized`: qa, qs, xs (and xs16) already hold the input.
bool D2GemvKQuantized(std::uint32_t w_type, std::uint32_t n,
                      const void* const* w, const std::uint32_t* m,
                      std::uint32_t k, float* const* y, std::uint32_t nrows,
                      const void* qa, const float* qs, const float* xs,
                      const float* xs16, hipStream_t stream);
bool D2Q8ToQ2K(const void* src, std::uint32_t rows, std::uint32_t k, void* dst,
               hipStream_t stream);

// --- hip/fast.hpp: the DFlash2 prefill injection -----------------------------

/// fast::GemmDenseK over `tokens` rows and the work items GemmDenseItems
/// wrote for them (ggml type 8, 12 or 14).
bool GemmDenseK(int w_type, const void* w, std::uint32_t m, std::uint32_t k,
                const void* ah, float* out, const std::int32_t* items,
                std::uint32_t tokens, std::uint32_t tile, hipStream_t stream);

}  // namespace gufo::models::inkling2::flat
