// Flat launchers for the Inkling 2 Mini DFlash2 drafter's kernels
// (adapters_drafters.hpp): the struct arguments of hip/q8_ops.hpp,
// hip/dflash2.hpp and fast::GemmDenseK filled as Gufo v0.40.0's dflash2.cpp
// fills them.
#include <hip/hip_runtime.h>

#include <bit>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>

#include "src/models/inkling2/hip/dflash2.hpp"
#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/hip/q8_ops.hpp"
#include "src/models/inkling2/kernels/adapters_drafters.hpp"

namespace gufo::models::inkling2::flat {
namespace {

namespace kf = gufo::models::inkling2::fast;

constexpr std::uint32_t kTypeQ8_0 = 8, kTypeQ2K = 10, kTypeQ4K = 12,
                        kTypeQ6K = 14;
/// Rows of the GEMVs' int8 activation tiles and their most rows.
constexpr std::uint32_t kTileRows = 16, kMaxGemvRows = 64;
/// q8's Gemv8Set holds three matrices.
constexpr std::uint32_t kMaxGemv8Mats = 3;

/// Every value fits the kernels' `int`.
bool FitInt(std::initializer_list<std::size_t> values) {
  for (const std::size_t v : values)
    if (v > static_cast<std::size_t>(INT_MAX))
      return false;
  return true;
}

int I(std::size_t v) {
  return static_cast<int>(v);
}

/// k_quant_q8 / k_quant_act's warps over `nrows` rows of k values.
std::size_t QuantWarps(std::uint32_t nrows, std::uint32_t k) {
  return std::size_t{(nrows + kTileRows - 1) / kTileRows} * kTileRows *
         (k / 32);
}

/// A producer's int8 copy of rows [row0, row0 + rows): none, or qa, qs, xs.
bool MakeKq(void* qa, float* qs, float* xs, std::uint32_t row0,
            std::size_t rows, d2::KqOut* q) {
  const bool some = qa != nullptr || qs != nullptr || xs != nullptr;
  const bool all = qa != nullptr && qs != nullptr && xs != nullptr;
  if (some != all || !FitInt({row0 + rows}))
    return false;
  *q = {qa, qs, xs};
  return true;
}

/// Gemv8NQ's geometry: n (1 to 3) Q8_0 matrices of m rows (multiples of 16),
/// K a multiple of 32, 1 to 64 input rows.
bool Gemv8Fits(std::uint32_t n, const std::uint32_t* m, std::uint32_t k,
               std::uint32_t nrows, int* mm) {
  if (n == 0 || n > kMaxGemv8Mats || nrows == 0 || nrows > kMaxGemvRows ||
      k == 0 || k % 32 != 0 || !FitInt({k}))
    return false;
  std::size_t blocks = 0;
  for (std::uint32_t i = 0; i < n; ++i) {
    if (m[i] == 0 || m[i] % kTileRows != 0 || !FitInt({m[i]}))
      return false;
    mm[i] = I(m[i]);
    blocks += m[i] / kTileRows;
  }
  return FitInt({blocks, QuantWarps(nrows, k) + 7});
}

/// GemvK's geometry: n (1 to 12) matrices of one K-quant type (Q2_K, Q4_K,
/// Q6_K) of m rows (multiples of 16), K a multiple of 256, 1 to 64 input
/// rows; Q2_K reads the 16-value sums xs16.
bool GemvKFits(std::uint32_t w_type, std::uint32_t n, const std::uint32_t* m,
               std::uint32_t k, std::uint32_t nrows, bool xs16, int* mm) {
  if ((w_type != kTypeQ2K && w_type != kTypeQ4K && w_type != kTypeQ6K) ||
      (w_type == kTypeQ2K && !xs16) || n == 0 || n > d2::kMaxGemvMats ||
      nrows == 0 || nrows > kMaxGemvRows || k == 0 || k % 256 != 0 ||
      !FitInt({k}))
    return false;
  std::size_t blocks = 0;
  for (std::uint32_t i = 0; i < n; ++i) {
    if (m[i] == 0 || m[i] % kTileRows != 0 || !FitInt({m[i]}))
      return false;
    mm[i] = I(m[i]);
    blocks += m[i] / kTileRows;
  }
  return FitInt({blocks, QuantWarps(nrows, k) + 7});
}

/// The block attention's geometry: splits 1 to kAttnSplits, a cache of at
/// least one row.
bool AttnFits(std::uint32_t cap, std::uint32_t window, std::uint32_t first,
              std::uint32_t nsplits, int max_splits) {
  return cap != 0 && nsplits != 0 &&
         nsplits <= static_cast<std::uint32_t>(max_splits) &&
         FitInt({cap, window, first});
}

/// D2BoundIds: an id outside [0, bound) becomes 0.
__global__ void __launch_bounds__(256)
    k_bound_ids(const std::int32_t* __restrict__ id, int n, std::uint32_t bound,
                std::int32_t* __restrict__ idx) {
  const int i =
      static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (i < n) {
    const std::int32_t v = id[i];
    idx[i] = static_cast<std::uint32_t>(v) < bound ? v : 0;
  }
}

}  // namespace

// --- hip/q8_ops.hpp
// -----------------------------------------------------------

void Q8Embed(const void* token_embd, const float* tok_norm,
             const std::int32_t* anchor, const float* mask, const float* w,
             float* x, float* h, void* h16, float eps, hipStream_t stream) {
  q8::Embed(stream, token_embd, tok_norm, anchor, mask, w, x, h,
            static_cast<_Float16*>(h16), eps);
}

bool Q8Gemv8(const void* w, std::uint32_t m, std::uint32_t k, const void* x,
             float* y, std::uint32_t nrows, void* qa, float* qs,
             hipStream_t stream) {
  int mm[1];
  if (!Gemv8Fits(1, &m, k, nrows, mm))
    return false;
  q8::Gemv8(stream, w, mm[0], I(k), static_cast<const _Float16*>(x), y,
            I(nrows), qa, qs);
  return true;
}

bool Q8QuantQ8(const void* x, std::uint32_t nrows, std::uint32_t k, void* qa,
               float* qs, hipStream_t stream) {
  if (nrows == 0 || k == 0 || k % 32 != 0 ||
      !FitInt({nrows, k, QuantWarps(nrows, k) + 7}))
    return false;
  q8::QuantQ8(stream, static_cast<const _Float16*>(x), I(nrows), I(k), qa, qs);
  return true;
}

bool Q8Gemv8NQ(std::uint32_t n, const void* const* w, const std::uint32_t* m,
               std::uint32_t k, float* const* y, std::uint32_t nrows,
               const void* qa, const float* qs, hipStream_t stream) {
  int mm[kMaxGemv8Mats];
  if (!Gemv8Fits(n, m, k, nrows, mm))
    return false;
  q8::Gemv8NQ(stream, I(n), w, mm, I(k), y, I(nrows), qa, qs);
  return true;
}

bool Q8ToHalf(const float* src, std::size_t n, void* dst, hipStream_t stream) {
  if (n == 0 || !FitInt({(n + 255) / 256}))
    return false;
  q8::ToHalf(stream, src, n, static_cast<_Float16*>(dst));
  return true;
}

// --- hip/dflash2.hpp
// -----------------------------------------------------------

bool D2RmsNorm(const float* x, const float* w, float* out, void* out16,
               std::uint32_t n, float eps, void* qa, float* qs, float* xs,
               hipStream_t stream) {
  d2::KqOut q{};
  if (n == 0 || !FitInt({n}) || !MakeKq(qa, qs, xs, 0, n, &q))
    return false;
  d2::RmsNorm(stream, x, w, out, static_cast<_Float16*>(out16), I(n), eps, q);
  return true;
}

bool D2Embed(const void* token_embd, const float* tok_norm,
             const std::int32_t* anchor, const float* mask, const float* w,
             float* x, float* h, void* h16, std::uint32_t sessions, float eps,
             void* qa, float* qs, float* xs, hipStream_t stream) {
  const std::size_t rows = std::size_t{sessions} * d2::kBlock;
  d2::KqOut q{};
  if (sessions == 0 || !FitInt({rows}) || !MakeKq(qa, qs, xs, 0, rows, &q))
    return false;
  d2::Embed(stream, token_embd, tok_norm, anchor, mask, w, x, h,
            static_cast<_Float16*>(h16), I(sessions), eps, q);
  return true;
}

bool D2QuantF32(const float* x, std::uint32_t n, std::uint32_t k, void* qa,
                float* qs, float* xs, std::uint32_t row0, hipStream_t stream) {
  // A thread per value, whole waves of one 32-value block (k % 256 == 0).
  d2::KqOut q{};
  if (n == 0 || k == 0 || k % 256 != 0 || qa == nullptr ||
      !FitInt({n, k, std::size_t{n} * (k / 256)}) ||
      !MakeKq(qa, qs, xs, row0, n, &q))
    return false;
  d2::QuantF32(stream, x, I(n), I(k), q, I(row0));
  return true;
}

bool D2KvStore5(std::uint32_t layers, const float* const* k,
                const float* const* v, const float* const* knorm,
                void* const* kc, void* const* vc, const std::uint32_t* cap,
                std::uint32_t ld, std::uint32_t pos0, std::uint32_t n,
                float theta, float eps, hipStream_t stream) {
  if (layers == 0 || layers > 5 || n == 0 || ld < d2::kKV ||
      !FitInt({ld, std::size_t{pos0} + n}))
    return false;
  d2::KvStore5Args a{};
  for (std::uint32_t l = 0; l < layers; ++l) {
    if (cap[l] == 0 || !FitInt({cap[l]}))
      return false;
    a.k[l] = k[l];
    a.v[l] = v[l];
    a.knorm[l] = knorm[l];
    a.kc[l] = static_cast<_Float16*>(kc[l]);
    a.vc[l] = static_cast<_Float16*>(vc[l]);
    a.cap[l] = I(cap[l]);
  }
  a.ld = I(ld);
  a.pos0 = I(pos0);
  a.n = I(n);
  a.theta = theta;
  a.eps = eps;
  a.layers = I(layers);
  d2::KvStore5(stream, a);
  return true;
}

bool D2DynConv(const float* x, const float* coef, const float* base,
               std::uint32_t side, float* out, void* out16, std::uint32_t n,
               void* qa, float* qs, float* xs, hipStream_t stream) {
  // k_dynconv: a thread per value of the n rows.
  d2::KqOut q{};
  if (n == 0 || side > 1 || !FitInt({std::size_t{n} * d2::kEmbd + 255}) ||
      !MakeKq(qa, qs, xs, 0, n, &q))
    return false;
  d2::DynConv(stream, x, coef, base, I(side), out,
              static_cast<_Float16*>(out16), I(n), q);
  return true;
}

bool D2ConvAddNorm(const float* y, const float* coef, const float* base,
                   float* x, const float* w, float* h, void* h16,
                   std::uint32_t n, float eps, void* qa, float* qs, float* xs,
                   hipStream_t stream) {
  d2::KqOut q{};
  if (n == 0 || !FitInt({n}) || !MakeKq(qa, qs, xs, 0, n, &q))
    return false;
  d2::ConvAddNorm(stream, y, coef, base, x, w, h, static_cast<_Float16*>(h16),
                  I(n), eps, q);
  return true;
}

bool D2Swiglu(const float* g, const float* u, void* out16, std::uint32_t n,
              void* qa, float* qs, float* xs, hipStream_t stream) {
  // k_swiglu leaves in whole waves, and a 32-value block of the int8 copy
  // is one wave's.
  d2::KqOut q{};
  if (n == 0 || n % 32 != 0 || !FitInt({std::size_t{n} + 255}) ||
      !MakeKq(qa, qs, xs, 0, (std::size_t{n} + d2::kFf - 1) / d2::kFf, &q))
    return false;
  d2::Swiglu(stream, g, u, static_cast<_Float16*>(out16), I(n), q);
  return true;
}

void D2QkNormRope(float* q, float* k, const float* qnorm, const float* knorm,
                  const std::int32_t* pos, float theta, float eps,
                  hipStream_t stream) {
  d2::QkNormRope(stream, q, k, qnorm, knorm, pos, theta, eps);
}

bool D2Attn(const float* q, const float* k, const float* v, const void* kc,
            const void* vc, std::uint32_t cap, const std::int32_t* pos,
            std::uint32_t window, std::uint32_t first, float* ws, void* out16,
            std::uint32_t nsplits, void* qa, float* qs, float* xs,
            std::uint32_t row0, hipStream_t stream) {
  d2::AttnArgs a{};
  if (!AttnFits(cap, window, first, nsplits, d2::kAttnSplits) ||
      !MakeKq(qa, qs, xs, row0, d2::kBlock, &a.kq))
    return false;
  a.q = q;
  a.k = k;
  a.v = v;
  a.kc = static_cast<const _Float16*>(kc);
  a.vc = static_cast<const _Float16*>(vc);
  a.cap = I(cap);
  a.pos = pos;
  a.window = I(window);
  a.first = I(first);
  a.ws = ws;
  a.out16 = static_cast<_Float16*>(out16);
  a.nsplits = I(nsplits);
  a.row0 = I(row0);
  d2::Attn(stream, a);
  return true;
}

bool D2TopK(const float* logits, std::uint32_t ld, std::uint32_t n,
            std::uint32_t rows, float* ws, float* vals, std::int32_t* ids,
            std::uint32_t kout, hipStream_t stream) {
  // k_tk_select finds the kout-th largest of the 32-value groups' maxima:
  // there must be kout groups.
  if ((kout != d2::kTopK && kout != d2::kShortlist) || rows == 0 ||
      rows > 65535 || n == 0 || ld < n || (std::size_t{n} + 31) / 32 < kout ||
      !FitInt({ld, std::size_t{n} + 31}))
    return false;
  d2::TopK(stream, logits, I(ld), I(n), I(rows), ws, vals, ids, I(kout));
  return true;
}

bool D2Rescore(const void* head, const void* h, const std::int32_t* ids,
               std::uint32_t rows, float* out, hipStream_t stream) {
  if (rows == 0 || !FitInt({std::size_t{rows} * d2::kShortlist + 7}))
    return false;
  d2::Rescore(stream, head, static_cast<const _Float16*>(h), ids, I(rows), out);
  return true;
}

bool D2Top16OfList(const float* v, const std::int32_t* id, std::uint32_t rows,
                   float* vals, std::int32_t* ids, hipStream_t stream) {
  if (rows == 0 || !FitInt({std::size_t{rows} * d2::kShortlist}))
    return false;
  d2::Top16OfList(stream, v, id, I(rows), vals, ids);
  return true;
}

bool D2BoundIds(const std::int32_t* id, std::uint32_t n, std::int32_t* idx,
                std::uint32_t bound, hipStream_t stream) {
  if (n == 0 || bound == 0 || !FitInt({std::size_t{n} + 255}))
    return false;
  k_bound_ids<<<(n + 255) / 256, 256, 0, stream>>>(id, I(n), bound, idx);
  return true;
}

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
              hipStream_t stream) {
  // A sequence walks at most its 7 uniforms.
  constexpr std::uint32_t kMaxProposals = 7;
  if (count == 0 || count > d2::kMaxSelect)
    return false;
  const std::uint32_t* u[kMaxProposals] = {u0_bits, u1_bits, u2_bits, u3_bits,
                                           u4_bits, u5_bits, u6_bits};
  d2::SelectBatch b{};
  for (std::uint32_t s = 0; s < count; ++s) {
    if (n[s] == 0 || n[s] > kMaxProposals)
      return false;
    d2::SelectSeq& q = b.seq[s];
    q.vals = vals[s];
    q.ids = ids[s];
    q.hid = hid[s];
    q.sf = sf[s];
    q.pf = pf[s];
    q.pa = pa[s];
    q.tokens = tokens[s];
    q.conf = conf[s];
    q.n = I(n[s]);
    q.temperature = std::bit_cast<float>(temperature_bits[s]);
    q.min_p = std::bit_cast<float>(min_p_bits[s]);
    for (std::uint32_t j = 0; j < kMaxProposals; ++j)
      q.u[j] = std::bit_cast<float>(u[j][s]);
  }
  b.count = I(count);
  d2::Select(stream, cap, b);
  return true;
}

bool D2GemvK(std::uint32_t w_type, std::uint32_t n, const void* const* w,
             const std::uint32_t* m, std::uint32_t k, const void* x,
             float* const* y, std::uint32_t nrows, void* qa, float* qs,
             float* xs, float* xs16, hipStream_t stream) {
  int mm[d2::kMaxGemvMats];
  if (!GemvKFits(w_type, n, m, k, nrows, xs16 != nullptr, mm))
    return false;
  d2::GemvK(stream, I(w_type), I(n), w, mm, I(k),
            static_cast<const _Float16*>(x), y, I(nrows), qa, qs, xs, xs16);
  return true;
}

bool D2GemvKQuantized(std::uint32_t w_type, std::uint32_t n,
                      const void* const* w, const std::uint32_t* m,
                      std::uint32_t k, float* const* y, std::uint32_t nrows,
                      const void* qa, const float* qs, const float* xs,
                      const float* xs16, hipStream_t stream) {
  int mm[d2::kMaxGemvMats];
  if (!GemvKFits(w_type, n, m, k, nrows, xs16 != nullptr, mm))
    return false;
  // `quantized`: the GEMV kernels only read qa, qs, xs and xs16.
  d2::GemvK(stream, I(w_type), I(n), w, mm, I(k), nullptr, y, I(nrows),
            const_cast<void*>(qa), const_cast<float*>(qs),
            const_cast<float*>(xs), const_cast<float*>(xs16), true);
  return true;
}

bool D2Q8ToQ2K(const void* src, std::uint32_t rows, std::uint32_t k, void* dst,
               hipStream_t stream) {
  // k_q8_to_q2k: a block per superblock of the rows.
  if (rows == 0 || rows % kTileRows != 0 || k == 0 || k % 256 != 0 ||
      !FitInt({rows, k, std::size_t{rows} * (k / 256)}))
    return false;
  d2::Q8ToQ2K(stream, src, I(rows), I(k), dst);
  return true;
}

// --- hip/fast.hpp
// --------------------------------------------------------------

bool GemmDenseK(int w_type, const void* w, std::uint32_t m, std::uint32_t k,
                const void* ah, float* out, const std::int32_t* items,
                std::uint32_t tokens, std::uint32_t tile, hipStream_t stream) {
  // Q8_0 takes GemmDense's K (2304 or 3072, or 9216 with 64-row items), the
  // K-quants K 2304 or 9216; m in whole items' row tiles.
  const bool q8 = w_type == static_cast<int>(kTypeQ8_0);
  const bool kq = w_type == static_cast<int>(kTypeQ4K) ||
                  w_type == static_cast<int>(kTypeQ6K);
  const bool k_ok = q8 ? k == 2304 || k == 3072 || (k == 9216 && tile == 64)
                       : k == 2304 || k == 9216;
  if ((!q8 && !kq) || !k_ok || (tile != 64 && tile != 128) || m == 0 ||
      m % tile != 0 || tokens == 0 || !FitInt({m}))
    return false;
  const std::uint32_t slots = (tokens + tile - 1) / tile;
  if (slots > 1024)
    return false;
  // DenseItemsOf's layout: the count, then `slots` experts, first rows and
  // row counts.
  const kf::GemmItems it{items,
                         items + 1,
                         items + 1 + slots,
                         items + 1 + 2 * std::size_t{slots},
                         I(slots),
                         I(tile)};
  kf::GemmDenseK(stream, w_type, w, I(m), I(k), ah, out, it);
  return true;
}

}  // namespace gufo::models::inkling2::flat
