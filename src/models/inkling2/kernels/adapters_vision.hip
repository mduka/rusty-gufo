// Flat launchers of the Inkling 2 Mini vision encoder's kernels
// (adapters.hpp), with the grids, block sizes and arguments of Gufo
// v0.39.0's vision/vision_encoder.hip (VisionEncoder::Impl::EncodeFast,
// FastGemm, RefT). The kernels sit in an anonymous namespace, so this
// translation unit includes them, once, and compiles with the extension's
// -O3.
#include <hip/hip_runtime.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

#include "src/models/inkling2/kernels/adapters.hpp"
#include "src/models/inkling2/vision/vision_encoder.hip"

namespace gufo::models::inkling2::flat {
namespace {

namespace kv = gufo::models::inkling2::vision;

/// Every value fits the kernels' `int`.
bool FitInt(std::initializer_list<std::size_t> values) {
  for (const std::size_t v : values)
    if (v > static_cast<std::size_t>(INT_MAX))
      return false;
  return true;
}

bool Aligned(const void* p, std::size_t bytes) {
  return reinterpret_cast<std::uintptr_t>(p) % bytes == 0;
}

/// EncodeFast's `blocks` lambda.
unsigned Blocks(std::size_t n, int t) {
  return unsigned((n + t - 1) / t);
}

/// FastGemm's geometry: f16 rows 16-byte aligned with strides of whole
/// 8-half chunks, N in 128-column tiles, K in 32-value steps.
bool FastGemmFits(const void* a, std::uint32_t lda, const void* w,
                  std::uint32_t ldw, std::uint32_t m, std::uint32_t n,
                  std::uint32_t k) {
  return m >= 1 && n >= 128 && n % 128 == 0 && k >= 32 && k % 32 == 0 &&
         lda >= k && ldw >= k && lda % 8 == 0 && ldw % 8 == 0 &&
         Aligned(a, 16) && Aligned(w, 16) &&
         FitInt({std::size_t{m} + 127, std::size_t{m} * lda,
                 std::size_t{n} * ldw});
}

/// FastGemm<EPI>: k_gemm_t<128, 128, 2, 4, EPI> over the f16 rows of A and
/// the f16 linear W (n rows of k, stride ldw).
template<int EPI>
void FastGemm(const void* a, std::uint32_t lda, const void* w,
              std::uint32_t ldw, std::uint32_t m, std::uint32_t n,
              std::uint32_t k, const kv::FastEpiArgs& ep, hipStream_t stream) {
  kv::k_gemm_t<128, 128, 2, 4, EPI>
      <<<dim3(int(n) / 128, (int(m) + 127) / 128), 256, 0, stream>>>(
          static_cast<const _Float16*>(a), int(lda),
          static_cast<const _Float16*>(w), int(ldw), int(m), int(k), ep);
}

}  // namespace

bool VisionPatchify(const std::uint8_t* image, std::uint32_t width,
                    std::uint32_t height, std::uint32_t grid_w,
                    std::uint32_t grid_h, const float* mean255,
                    const float* std255, float* patches, hipStream_t stream) {
  const std::size_t count = std::size_t{grid_w} * grid_h * kv::kPatchElems;
  if (width == 0 || height == 0 || grid_w == 0 || grid_h == 0 ||
      !FitInt({width, height, std::size_t{grid_w} * kv::kPatch,
               std::size_t{grid_h} * kv::kPatch, count}))
    return false;
  kv::k_patchify<<<Blocks(count, 256), 256, 0, stream>>>(
      image, int(width), int(height), int(grid_w), int(grid_h), mean255, std255,
      patches);
  return true;
}

bool VisionGemmF32(const float* a, std::uint32_t lda, const float* w,
                   std::uint32_t ldw, std::uint32_t m, std::uint32_t n,
                   std::uint32_t k, float* c, std::uint32_t ldc,
                   hipStream_t stream) {
  if (m == 0 || n == 0 || k == 0 || lda < k || ldw < k || ldc < n ||
      !FitInt({std::size_t{m} + 63, std::size_t{n} + 63}))
    return false;
  kv::k_gemm_ref<kv::kT_F32, kv::kEpiStore>
      <<<dim3((int(n) + 63) / 64, (int(m) + 63) / 64), 256, 0, stream>>>(
          a, int(lda), reinterpret_cast<const std::uint8_t*>(w),
          std::size_t{ldw} * 4, int(m), int(n), int(k), nullptr, nullptr, c,
          int(ldc));
  return true;
}

bool VisionEmbed(const float* patch_rows, const float* cls,
                 const float* cls_pos, const float* pos, std::uint32_t grid_w,
                 std::uint32_t grid_h, float* x, hipStream_t stream) {
  const std::size_t count = (std::size_t{grid_w} * grid_h + 1) * kv::kEmbd;
  if (grid_w == 0 || grid_h == 0 || !FitInt({grid_w, grid_h, count}))
    return false;
  kv::k_embed<<<Blocks(count, 256), 256, 0, stream>>>(
      patch_rows, cls, cls_pos, pos, int(grid_w), int(grid_h), x);
  return true;
}

bool VisionLayerNormInPlace(float* x, const float* w, const float* b,
                            std::uint32_t rows, float eps, hipStream_t stream) {
  if (rows == 0 || !FitInt({rows}))
    return false;
  kv::k_layernorm<float><<<rows, 256, 0, stream>>>(x, w, b, x, kv::kEmbd, eps);
  return true;
}

bool VisionLayerNormHalf(const float* x, const float* w, const float* b,
                         void* y, std::uint32_t ldy, std::uint32_t rows,
                         float eps, hipStream_t stream) {
  if (rows == 0 || ldy < std::uint32_t{kv::kEmbd} ||
      !FitInt({rows, std::size_t{rows} * ldy}))
    return false;
  kv::k_layernorm<_Float16><<<rows, 256, 0, stream>>>(
      x, w, b, static_cast<_Float16*>(y), int(ldy), eps);
  return true;
}

bool VisionRopeTable(float* rope, std::uint32_t positions, float theta,
                     hipStream_t stream) {
  if (positions == 0 || !Aligned(rope, 8) ||
      !FitInt({std::size_t{positions} * 16}))
    return false;
  kv::k_rope_table<<<Blocks(std::size_t{positions} * 16, 256), 256, 0,
                     stream>>>(reinterpret_cast<float2*>(rope), int(positions),
                               theta);
  return true;
}

bool VisionGemmQkv(const void* a, std::uint32_t lda, const void* w,
                   std::uint32_t ldw, std::uint32_t m, std::uint32_t k,
                   const float* bias, void* q, void* key, void* vt,
                   std::uint32_t ldvt, std::uint32_t grid_w, float qscale,
                   const float* rope, hipStream_t stream) {
  constexpr std::uint32_t n = 3 * kv::kEmbd;
  if (!FastGemmFits(a, lda, w, ldw, m, n, k) || grid_w == 0 ||
      ldvt % 128 != 0 || ldvt < m || !Aligned(vt, 16) || !Aligned(rope, 8) ||
      !FitInt({grid_w, std::size_t{kv::kEmbd} * ldvt}))
    return false;
  kv::FastEpiArgs ep{};
  ep.H = static_cast<_Float16*>(q);
  ep.K16 = static_cast<_Float16*>(key);
  ep.VT = static_cast<_Float16*>(vt);
  ep.ldvt = int(ldvt);
  ep.gw = int(grid_w);
  ep.qscale = qscale;
  ep.rope = reinterpret_cast<const float2*>(rope);
  ep.bias = bias;
  FastGemm<kv::kFQkv>(a, lda, w, ldw, m, n, k, ep, stream);
  return true;
}

bool VisionAttention(const void* q, const void* k, const void* vt,
                     std::uint32_t ldvt, void* out, std::uint32_t ldo,
                     std::uint32_t n, hipStream_t stream) {
  if (n == 0 || ldvt % 128 != 0 || ldvt < n || ldo < std::uint32_t{kv::kEmbd} ||
      ldo % 8 != 0 || !Aligned(q, 16) || !Aligned(k, 16) || !Aligned(vt, 16) ||
      !Aligned(out, 16) ||
      !FitInt({std::size_t{n} + 127, std::size_t{n} * kv::kEmbd,
               std::size_t{n} * ldo, std::size_t{kv::kEmbd} * ldvt}))
    return false;
  kv::k_attn_h<<<dim3((int(n) + 127) / 128, kv::kHeads), 256, 0, stream>>>(
      static_cast<const _Float16*>(q), static_cast<const _Float16*>(k),
      static_cast<const _Float16*>(vt), int(ldvt), static_cast<_Float16*>(out),
      int(ldo), int(n));
  return true;
}

bool VisionGemmResScale(const void* a, std::uint32_t lda, const void* w,
                        std::uint32_t ldw, std::uint32_t m, std::uint32_t n,
                        std::uint32_t k, const float* bias, const float* ls,
                        float* c, std::uint32_t ldc, hipStream_t stream) {
  if (!FastGemmFits(a, lda, w, ldw, m, n, k) || ldc < n ||
      !FitInt({std::size_t{m} * ldc}))
    return false;
  kv::FastEpiArgs ep{};
  ep.bias = bias;
  ep.ls = ls;
  ep.C = c;
  ep.ldc = int(ldc);
  FastGemm<kv::kFResScale>(a, lda, w, ldw, m, n, k, ep, stream);
  return true;
}

bool VisionGemmGeluHalf(const void* a, std::uint32_t lda, const void* w,
                        std::uint32_t ldw, std::uint32_t m, std::uint32_t n,
                        std::uint32_t k, const float* bias, void* h,
                        std::uint32_t ldh, hipStream_t stream) {
  if (!FastGemmFits(a, lda, w, ldw, m, n, k) || ldh < n ||
      !FitInt({std::size_t{m} * ldh}))
    return false;
  kv::FastEpiArgs ep{};
  ep.bias = bias;
  ep.H = static_cast<_Float16*>(h);
  ep.ldc = int(ldh);
  FastGemm<kv::kFGeluH>(a, lda, w, ldw, m, n, k, ep, stream);
  return true;
}

bool VisionGemmStore(const void* a, std::uint32_t lda, const void* w,
                     std::uint32_t ldw, std::uint32_t m, std::uint32_t n,
                     std::uint32_t k, const float* bias, float* c,
                     std::uint32_t ldc, hipStream_t stream) {
  if (!FastGemmFits(a, lda, w, ldw, m, n, k) || ldc < n ||
      !FitInt({std::size_t{m} * ldc}))
    return false;
  kv::FastEpiArgs ep{};
  ep.bias = bias;
  ep.C = c;
  ep.ldc = int(ldc);
  FastGemm<kv::kFStore>(a, lda, w, ldw, m, n, k, ep, stream);
  return true;
}

bool VisionMergeHalf(const float* x, std::uint32_t grid_w, std::uint32_t tok_w,
                     std::uint32_t tok_h, void* out, std::uint32_t ldm,
                     hipStream_t stream) {
  const std::size_t total =
      std::size_t{tok_w} * tok_h * 4 * std::size_t{kv::kEmbd};
  if (tok_w == 0 || tok_h == 0 || grid_w < 2 * std::size_t{tok_w} ||
      ldm < 4 * std::uint32_t{kv::kEmbd} ||
      !FitInt({grid_w, std::size_t{tok_w} * tok_h * ldm, total}))
    return false;
  kv::k_merge_h<<<Blocks(total, 256), 256, 0, stream>>>(
      x, int(grid_w), int(tok_w), static_cast<_Float16*>(out), int(ldm), total);
  return true;
}

}  // namespace gufo::models::inkling2::flat
