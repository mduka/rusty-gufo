// Flat launchers for the DFlash2 drafter's kernels (adapters_dflash2.hpp):
// the struct arguments of rocm/dflash2.hpp filled as Gufo v0.42.0's
// dflash2.cpp fills them, at the drafter's d2::Shape.
#include <hip/hip_runtime.h>

#include <bit>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

#include "src/families/qwen/qwen4exp_engine/kernels/adapters_dflash2.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/dflash2_kernels.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

constexpr std::uint32_t kTypeQ2K = 10, kTypeQ4K = 12, kTypeQ6K = 14;
/// Rows of the GEMVs' int8 activation tiles and their most rows, except a
/// row-invariant Q4_K or Q6_K GemvK's (d2::kMaxGemvRows).
constexpr std::uint32_t kTileRows = 16, kMaxGemvRows = 64;
/// A sequence walks at most its 7 uniforms.
constexpr std::uint32_t kMaxProposals = 7;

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

/// k_quant_act's warps over `nrows` rows of k values.
std::size_t QuantWarps(std::uint32_t nrows, std::uint32_t k) {
  return std::size_t{(nrows + kTileRows - 1) / kTileRows} * kTileRows *
         (k / 32);
}

/// A producer's int8 copy of rows [row0, row0 + rows): none, or qa, qs, xs.
bool MakeKq(void* qa, float* qs, float* xs, std::size_t row0, std::size_t rows,
            d2::KqOut* q) {
  const bool some = qa != nullptr || qs != nullptr || xs != nullptr;
  const bool all = qa != nullptr && qs != nullptr && xs != nullptr;
  if (some != all || !FitInt({row0 + rows}))
    return false;
  *q = {qa, qs, xs};
  return true;
}

/// GemvK's geometry: n (1 to 12) matrices of one K-quant type (Q2_K, Q4_K,
/// Q6_K) of m rows (multiples of 16), K a multiple of 256, 1 to 64 input
/// rows (Q4_K and Q6_K with row_invariant: up to d2::kMaxGemvRows); Q2_K
/// reads the 16-value sums xs16.
bool GemvKFits(std::uint32_t w_type, std::uint32_t n, const std::uint32_t* m,
               std::uint32_t k, std::uint32_t nrows, bool xs16,
               bool row_invariant, int* mm) {
  const std::uint32_t most = row_invariant && w_type != kTypeQ2K
                                 ? std::uint32_t{d2::kMaxGemvRows}
                                 : kMaxGemvRows;
  if ((w_type != kTypeQ2K && w_type != kTypeQ4K && w_type != kTypeQ6K) ||
      (w_type == kTypeQ2K && !xs16) || n == 0 || n > d2::kMaxGemvMats ||
      nrows == 0 || nrows > most || k == 0 || k % 256 != 0 || !FitInt({k}))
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

/// The tables of a batch (`TableBatch`): table g's ids at
/// tables + g * kTableRows, scoring rows row0[g] .. row0[g] + rows[g] of
/// `hrows`.
bool MakeTables(std::uint32_t count, const std::int32_t* tables,
                const std::uint32_t* table_count, const std::uint32_t* row0,
                const std::uint32_t* rows, std::uint32_t hrows,
                d2::TableBatch* b) {
  if (count == 0 || count > d2::kMaxSelect || hrows == 0 || !FitInt({hrows}))
    return false;
  *b = {};
  for (std::uint32_t g = 0; g < count; ++g) {
    if (table_count[g] > d2::kTableRows || rows[g] == 0 ||
        std::size_t{row0[g]} + rows[g] > hrows)
      return false;
    b->seq[g] = {tables + std::size_t{g} * d2::kTableRows, I(table_count[g]),
                 I(row0[g]), I(rows[g])};
  }
  b->count = I(count);
  return true;
}

/// A drafter's widths (d2::Shape); false for a shape the kernels are not
/// compiled for.
bool MakeShape(std::uint32_t embd, std::uint32_t heads, std::uint32_t kv_heads,
               std::uint32_t ff, d2::Shape* sh) {
  if (!FitInt({embd, heads, kv_heads, ff}))
    return false;
  *sh = {I(embd), I(heads), I(kv_heads), I(ff)};
  return d2::KnownShape(*sh);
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

bool D2RmsNorm(std::uint32_t embd, std::uint32_t heads, std::uint32_t kv_heads,
               std::uint32_t ff, const float* x, const float* w, float* out,
               __half* out16, std::uint32_t n, float eps, void* qa, float* qs,
               float* xs, hipStream_t stream) {
  d2::KqOut q{};
  d2::Shape sh{};
  if (!MakeShape(embd, heads, kv_heads, ff, &sh) || n == 0 || !FitInt({n}) ||
      !MakeKq(qa, qs, xs, 0, n, &q))
    return false;
  d2::RmsNorm(stream, sh, x, w, out, reinterpret_cast<_Float16*>(out16), I(n),
              eps, q);
  return true;
}

bool D2Embed(std::uint32_t embd, std::uint32_t heads, std::uint32_t kv_heads,
             std::uint32_t ff, const void* token_embd,
             const std::int32_t* anchor, const float* mask, const float* w,
             float* x, float* h, __half* h16, std::uint32_t sessions, float eps,
             void* qa, float* qs, float* xs, hipStream_t stream) {
  const std::size_t rows = std::size_t{sessions} * d2::kBlock;
  d2::KqOut q{};
  d2::Shape sh{};
  if (!MakeShape(embd, heads, kv_heads, ff, &sh) || sessions == 0 ||
      !FitInt({rows}) || !MakeKq(qa, qs, xs, 0, rows, &q))
    return false;
  d2::Embed(stream, sh, token_embd, anchor, mask, w, x, h,
            reinterpret_cast<_Float16*>(h16), I(sessions), eps, q);
  return true;
}

bool D2EmbedRow(std::uint32_t embd, std::uint32_t heads, std::uint32_t kv_heads,
                std::uint32_t ff, const void* token_embd,
                const std::int32_t* id, float* x, hipStream_t stream) {
  d2::Shape sh{};
  if (!MakeShape(embd, heads, kv_heads, ff, &sh))
    return false;
  d2::EmbedRow(stream, sh, token_embd, id, x);
  return true;
}

bool D2KvStore5(std::uint32_t embd, std::uint32_t heads, std::uint32_t kv_heads,
                std::uint32_t ff, std::uint32_t layers, const float* const* k,
                const float* const* v, const float* const* knorm,
                __half* const* kc, __half* const* vc, const std::uint32_t* cap,
                std::uint32_t ld, std::uint32_t pos0, std::uint32_t n,
                float theta, float eps, hipStream_t stream) {
  d2::Shape sh{};
  if (!MakeShape(embd, heads, kv_heads, ff, &sh) || layers == 0 || layers > 5 ||
      n == 0 || n > 65535 || ld < static_cast<std::uint32_t>(sh.kv()) ||
      !FitInt({ld, std::size_t{pos0} + n}))
    return false;
  d2::KvStore5Args a{};
  for (std::uint32_t l = 0; l < layers; ++l) {
    if (cap[l] == 0 || !FitInt({cap[l]}))
      return false;
    a.k[l] = k[l];
    a.v[l] = v[l];
    a.knorm[l] = knorm[l];
    a.kc[l] = reinterpret_cast<_Float16*>(kc[l]);
    a.vc[l] = reinterpret_cast<_Float16*>(vc[l]);
    a.cap[l] = I(cap[l]);
  }
  a.ld = I(ld);
  a.pos0 = I(pos0);
  a.n = I(n);
  a.theta = theta;
  a.eps = eps;
  a.layers = I(layers);
  d2::KvStore5(stream, sh, a);
  return true;
}

bool D2DynConv(std::uint32_t embd, std::uint32_t heads, std::uint32_t kv_heads,
               std::uint32_t ff, const float* x, const float* coef,
               const float* base, std::uint32_t side, float* out, __half* out16,
               std::uint32_t n, void* qa, float* qs, float* xs,
               hipStream_t stream) {
  // k_dynconv: a thread per value of the n rows.
  d2::KqOut q{};
  d2::Shape sh{};
  if (!MakeShape(embd, heads, kv_heads, ff, &sh) || n == 0 || side > 1 ||
      !FitInt({std::size_t{n} * embd + 255}) || !MakeKq(qa, qs, xs, 0, n, &q))
    return false;
  d2::DynConv(stream, sh, x, coef, base, I(side), out,
              reinterpret_cast<_Float16*>(out16), I(n), q);
  return true;
}

bool D2ConvAddNorm(std::uint32_t embd, std::uint32_t heads,
                   std::uint32_t kv_heads, std::uint32_t ff, const float* y,
                   const float* coef, const float* base, float* x,
                   const float* w, float* h, __half* h16, std::uint32_t n,
                   float eps, void* qa, float* qs, float* xs,
                   hipStream_t stream) {
  d2::KqOut q{};
  d2::Shape sh{};
  if (!MakeShape(embd, heads, kv_heads, ff, &sh) || n == 0 || !FitInt({n}) ||
      !MakeKq(qa, qs, xs, 0, n, &q))
    return false;
  d2::ConvAddNorm(stream, sh, y, coef, base, x, w, h,
                  reinterpret_cast<_Float16*>(h16), I(n), eps, q);
  return true;
}

bool D2Swiglu(std::uint32_t embd, std::uint32_t heads, std::uint32_t kv_heads,
              std::uint32_t ff, const float* g, const float* u, __half* out16,
              std::uint32_t n, void* qa, float* qs, float* xs,
              hipStream_t stream) {
  // k_swiglu leaves in whole waves, and a 32-value block of the int8 copy
  // is one wave's.
  d2::KqOut q{};
  d2::Shape sh{};
  if (!MakeShape(embd, heads, kv_heads, ff, &sh) || n == 0 || n % 32 != 0 ||
      !FitInt({std::size_t{n} + 255}) ||
      !MakeKq(qa, qs, xs, 0, (std::size_t{n} + sh.ff - 1) / sh.ff, &q))
    return false;
  d2::Swiglu(stream, sh, g, u, reinterpret_cast<_Float16*>(out16), I(n), q);
  return true;
}

bool D2QkNormRope(std::uint32_t embd, std::uint32_t heads,
                  std::uint32_t kv_heads, std::uint32_t ff, float* q, float* k,
                  const float* qnorm, const float* knorm,
                  const std::int32_t* pos, float theta, float eps,
                  std::uint32_t sessions, hipStream_t stream) {
  d2::Shape sh{};
  if (!MakeShape(embd, heads, kv_heads, ff, &sh) || sessions == 0 ||
      sessions > 65535)
    return false;
  d2::QkNormRope(stream, sh, q, k, qnorm, knorm, pos, theta, eps, I(sessions));
  return true;
}

bool D2Attn(std::uint32_t embd, std::uint32_t heads, std::uint32_t kv_heads,
            std::uint32_t ff, std::uint32_t count, const float* q,
            const float* k, const float* v, const __half* const* kc,
            const __half* const* vc, const std::uint32_t* cap,
            const std::int32_t* pos, std::uint32_t window,
            const std::uint32_t* first, float* const* ws,
            const std::uint32_t* nsplits, __half* out16, void* qa, float* qs,
            float* xs, bool causal, hipStream_t stream) {
  d2::Shape sh{};
  if (!MakeShape(embd, heads, kv_heads, ff, &sh) || count == 0 ||
      count > d2::kMaxSelect || !FitInt({window}))
    return false;
  d2::KqOut kq{};
  if (!MakeKq(qa, qs, xs, 0, std::size_t{count} * d2::kBlock, &kq))
    return false;
  d2::AttnBatch b{};
  for (std::uint32_t g = 0; g < count; ++g) {
    if (cap[g] == 0 || nsplits[g] == 0 || nsplits[g] > d2::kAttnSplits ||
        !FitInt({cap[g], first[g]}))
      return false;
    const std::size_t row = std::size_t{g} * d2::kBlock;
    d2::AttnArgs& a = b.a[g];
    a.q = q + row * sh.q();
    a.k = k + row * sh.kv();
    a.v = v + row * sh.kv();
    a.kc = reinterpret_cast<const _Float16*>(kc[g]);
    a.vc = reinterpret_cast<const _Float16*>(vc[g]);
    a.cap = I(cap[g]);
    a.pos = pos + g;
    a.window = I(window);
    a.first = I(first[g]);
    a.ws = ws[g];
    a.out16 = out16 == nullptr
                  ? nullptr
                  : reinterpret_cast<_Float16*>(out16) + row * sh.q();
    a.nsplits = I(nsplits[g]);
    a.kq = kq;
    a.row0 = I(row);
    a.causal = causal;
  }
  b.count = I(count);
  d2::Attn(stream, sh, b);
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

bool D2Rescore(std::uint32_t embd, std::uint32_t heads, std::uint32_t kv_heads,
               std::uint32_t ff, const void* head, const __half* h,
               const std::int32_t* ids, std::uint32_t rows, float* out,
               hipStream_t stream) {
  d2::Shape sh{};
  if (!MakeShape(embd, heads, kv_heads, ff, &sh) || rows == 0 ||
      !FitInt({std::size_t{rows} * d2::kShortlist + 7}))
    return false;
  d2::Rescore(stream, sh, head, reinterpret_cast<const _Float16*>(h), ids,
              I(rows), out);
  return true;
}

bool D2Top16OfList(const float* v, const std::int32_t* id, std::uint32_t rows,
                   float* vals, std::int32_t* ids, hipStream_t stream) {
  if (rows == 0 || !FitInt({std::size_t{rows} * d2::kShortlist}))
    return false;
  d2::Top16OfList(stream, v, id, I(rows), vals, ids);
  return true;
}

bool D2RescoreTable(std::uint32_t embd, std::uint32_t heads,
                    std::uint32_t kv_heads, std::uint32_t ff, const void* head,
                    const __half* h, std::uint32_t count,
                    const std::int32_t* tables,
                    const std::uint32_t* table_count, const std::uint32_t* row0,
                    const std::uint32_t* rows, std::uint32_t hrows, float* out,
                    hipStream_t stream) {
  d2::TableBatch b{};
  d2::Shape sh{};
  if (!MakeShape(embd, heads, kv_heads, ff, &sh) ||
      !MakeTables(count, tables, table_count, row0, rows, hrows, &b))
    return false;
  d2::RescoreTable(stream, sh, head, reinterpret_cast<const _Float16*>(h), b,
                   out);
  return true;
}

bool D2Top16OfListTable(const float* v, const std::int32_t* id,
                        const float* tab, std::uint32_t count,
                        const std::int32_t* tables,
                        const std::uint32_t* table_count,
                        const std::uint32_t* row0, const std::uint32_t* rows,
                        std::uint32_t hrows, float* vals, std::int32_t* ids,
                        hipStream_t stream) {
  d2::TableBatch b{};
  if (!MakeTables(count, tables, table_count, row0, rows, hrows, &b) ||
      !FitInt({std::size_t{hrows} * d2::kShortlist}))
    return false;
  d2::Top16OfListTable(stream, v, id, tab, b, I(hrows), vals, ids);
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
              float* const* conf, std::uint32_t* const* mass,
              const std::uint32_t* n, const std::uint32_t* temperature_bits,
              const std::uint32_t* top_p_bits, const std::uint32_t* min_p_bits,
              const std::uint32_t* u0_bits, const std::uint32_t* u1_bits,
              const std::uint32_t* u2_bits, const std::uint32_t* u3_bits,
              const std::uint32_t* u4_bits, const std::uint32_t* u5_bits,
              const std::uint32_t* u6_bits, hipStream_t stream) {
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
    q.mass = mass[s];
    q.n = I(n[s]);
    q.temperature = std::bit_cast<float>(temperature_bits[s]);
    q.top_p = std::bit_cast<float>(top_p_bits[s]);
    q.min_p = std::bit_cast<float>(min_p_bits[s]);
    for (std::uint32_t j = 0; j < kMaxProposals; ++j)
      q.u[j] = std::bit_cast<float>(u[j][s]);
  }
  b.count = I(count);
  d2::Select(stream, cap, b);
  return true;
}

bool D2GemvK(std::uint32_t w_type, std::uint32_t n, const void* const* w,
             const std::uint32_t* m, std::uint32_t k, const __half* x,
             float* const* y, std::uint32_t nrows, void* qa, float* qs,
             float* xs, float* xs16, bool row_invariant, hipStream_t stream) {
  int mm[d2::kMaxGemvMats];
  if (!GemvKFits(w_type, n, m, k, nrows, xs16 != nullptr, row_invariant, mm))
    return false;
  d2::GemvK(stream, I(w_type), I(n), w, mm, I(k),
            reinterpret_cast<const _Float16*>(x), y, I(nrows), qa, qs, xs, xs16,
            false, row_invariant);
  return true;
}

bool D2GemvKQuantized(std::uint32_t w_type, std::uint32_t n,
                      const void* const* w, const std::uint32_t* m,
                      std::uint32_t k, float* const* y, std::uint32_t nrows,
                      const void* qa, const float* qs, const float* xs,
                      const float* xs16, bool row_invariant,
                      hipStream_t stream) {
  int mm[d2::kMaxGemvMats];
  if (!GemvKFits(w_type, n, m, k, nrows, xs16 != nullptr, row_invariant, mm))
    return false;
  // `quantized`: the GEMV kernels only read qa, qs, xs and xs16.
  d2::GemvK(stream, I(w_type), I(n), w, mm, I(k), nullptr, y, I(nrows),
            const_cast<void*>(qa), const_cast<float*>(qs),
            const_cast<float*>(xs), const_cast<float*>(xs16), true,
            row_invariant);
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

/// The feature launches' geometry: two channels a thread, a 512-channel
/// block of a row.
bool FeatureFits(std::uint32_t hidden, std::uint32_t row0, std::uint32_t n,
                 std::uint32_t ld, std::uint32_t slot) {
  return hidden != 0 && hidden % 512 == 0 && n != 0 && n <= 65535 &&
         slot < d2::kFeatures && std::size_t{slot + 1} * hidden <= ld &&
         FitInt({hidden, std::size_t{row0} + n, ld});
}

bool D2HcMean(std::uint32_t hidden, const float* res, std::uint32_t row0,
              std::uint32_t n, __half* out, std::uint32_t ld,
              std::uint32_t slot, hipStream_t stream) {
  if (!FeatureFits(hidden, row0, n, ld, slot))
    return false;
  d2::HcMean(stream, I(hidden), res, I(row0), I(n),
             reinterpret_cast<_Float16*>(out), I(ld), I(slot));
  return true;
}

bool D2MixedFeature(std::uint32_t hidden, const float* mixed,
                    std::uint32_t row0, std::uint32_t n, __half* out,
                    std::uint32_t ld, std::uint32_t slot, hipStream_t stream) {
  if (!FeatureFits(hidden, row0, n, ld, slot))
    return false;
  d2::MixedFeature(stream, I(hidden), mixed, I(row0), I(n),
                   reinterpret_cast<_Float16*>(out), I(ld), I(slot));
  return true;
}

bool D2DequantRows256(WeightType w_type, const void* w, const std::int32_t* ids,
                      std::uint32_t n, float* out, hipStream_t stream) {
  const auto type = static_cast<std::uint32_t>(w_type);
  if ((type != kTypeQ4K && type != kTypeQ6K) || n == 0 || !FitInt({n}))
    return false;
  d2::DequantRows256(stream, I(type), w, ids, I(n), out);
  return true;
}

bool D2StoreRing(std::uint32_t embd, std::uint32_t heads,
                 std::uint32_t kv_heads, std::uint32_t ff, const __half* src,
                 __half* ring, std::uint32_t cap, std::uint32_t pos0,
                 std::uint32_t n, hipStream_t stream) {
  d2::Shape sh{};
  if (!MakeShape(embd, heads, kv_heads, ff, &sh) || cap == 0 || n == 0 ||
      !FitInt({cap, std::size_t{pos0} + n}))
    return false;
  d2::StoreRing(stream, sh, reinterpret_cast<const _Float16*>(src),
                reinterpret_cast<_Float16*>(ring), I(cap), I(pos0), I(n));
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
