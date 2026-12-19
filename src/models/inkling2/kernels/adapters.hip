// Flat launchers for the Inkling 2 Mini kernels (adapters.hpp).
#include <hip/hip_runtime.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

#include "src/models/inkling2/kernels/adapters.hpp"

namespace gufo::models::inkling2::flat {
namespace {

namespace kh = gufo::models::inkling2::hip;
namespace kf = gufo::models::inkling2::fast;

constexpr int kEmbd = 2304;
constexpr int kExperts = 128;
constexpr int kFf = 1152;
constexpr int kTypeF32 = 0, kTypeF16 = 1, kTypeQ8_0 = 8, kTypeBf16 = 30,
              kTypeNvfp4 = 40;
// The attention projections of a visit (ProjMulti's matrices) and their rows.
constexpr int kProjRows[5] = {3072, 3072, 384, 1024, 1024};
constexpr int kSinkRows = 24, kConvTapRows = 32;
// Float offsets of the K and V histories in a visit's [6656][3] history.
constexpr int kConvOffK = 0, kConvOffV = 1024;

/// Every value fits the kernels' `int`.
bool Fit(std::initializer_list<std::size_t> values) {
  for (const std::size_t v : values)
    if (v > static_cast<std::size_t>(INT_MAX))
      return false;
  return true;
}

int I(std::size_t v) {
  return static_cast<int>(v);
}

/// GGML type of an expert tensor -> the fast kernels' format, or -1.
int ExpertFormat(int type) {
  return type == kTypeQ8_0    ? kf::kFmtQ8
         : type == kTypeNvfp4 ? kf::kFmtNvfp4
                              : -1;
}

bool SmallType(int type) {
  return type == kTypeF32 || type == kTypeF16 || type == kTypeBf16;
}

/// The kernels evaluate SITU with Inkling 2 Mini's constants only.
bool Situ(float beta, float lb) {
  return beta == 4.0F && lb == 25.0F;
}

// --- slot tables
// ---------------------------------------------------------------

// gufo_hip::SlotTable writes `{ k, v, history, i32 rows, i32 pad }` entries;
// the shim checks size and alignment, the fields are checked here.
static_assert(sizeof(kf::SlotEntry) == 32 && alignof(kf::SlotEntry) == 8);
static_assert(offsetof(kf::SlotEntry, k) == 0 &&
              offsetof(kf::SlotEntry, v) == 8 &&
              offsetof(kf::SlotEntry, conv) == 16 &&
              offsetof(kf::SlotEntry, cap) == 24);

// --- projections
// ------------------------------------------------------------------

/// The five attention projections and up to three small ones.
struct Tiny {
  const void* w = nullptr;
  int type = 0;
  int rows = 0;
  float* y = nullptr;
  int stride = 0;
};

bool AttnSpec(const void* const (&w)[5], std::uint32_t inputs,
              std::initializer_list<Tiny> tiny, kf::ProjSpec* ps) {
  if (inputs != 1 && inputs != 3)
    return false;
  const int in[5] = {0, 0, 0, inputs == 3 ? 1 : 0, inputs == 3 ? 2 : 0};
  ps->n = 5;
  for (int i = 0; i < 5; ++i) {
    ps->w[i] = w[i];
    ps->m[i] = kProjRows[i];
    ps->in[i] = in[i];
  }
  // The sink reads input 0, the K and V taps the inputs of k and v.
  const int tin[3] = {0, in[3], in[4]};
  ps->tn = 0;
  for (const Tiny& t : tiny) {
    if (!SmallType(t.type) || t.stride < t.rows)
      return false;
    ps->tw[ps->tn] = t.w;
    ps->ttype[ps->tn] = t.type;
    ps->trows[ps->tn] = t.rows;
    ps->tin[ps->tn] = tin[ps->tn];
    ps->ty[ps->tn] = t.y;
    ps->tys[ps->tn] = t.stride;
    ++ps->tn;
  }
  return true;
}

bool ProjMulti(const void* const (&w)[5], std::initializer_list<Tiny> tiny,
               const float* x, std::uint32_t inputs, std::uint32_t ldx,
               float* y, std::uint32_t ldy, std::uint32_t nb,
               hipStream_t stream) {
  kf::ProjSpec ps{};
  if (nb == 0 || nb > 8 || !Fit({ldx, ldy}) || !AttnSpec(w, inputs, tiny, &ps))
    return false;
  kf::ProjMulti(stream, ps, x, I(inputs), y, I(nb), I(ldx), I(ldy));
  return true;
}

bool ProjMma(const void* const (&w)[5], std::initializer_list<Tiny> tiny,
             const void* qa, const float* qs, const float* x,
             std::uint32_t inputs, std::uint32_t ldx, float* y,
             std::uint32_t ldy, std::uint32_t nb, hipStream_t stream) {
  kf::ProjSpec ps{};
  if (nb == 0 || nb > kMaxRows || !Fit({ldx, ldy}) ||
      !AttnSpec(w, inputs, tiny, &ps))
    return false;
  return kf::ProjMma(stream, ps, qa, qs, I(inputs), y, I(nb), I(ldx), I(ldy),
                     x);
}

bool Tiny3(std::initializer_list<Tiny> tiny, const float* x,
           std::uint32_t inputs, std::uint32_t ldx, std::uint32_t nb,
           hipStream_t stream) {
  if ((inputs != 1 && inputs != 3) || nb == 0 || !Fit({ldx, nb}))
    return false;
  const int tin[3] = {0, inputs == 3 ? 1 : 0, inputs == 3 ? 2 : 0};
  kf::TinyJobs tj{};
  tj.n = 0;
  for (const Tiny& t : tiny) {
    if (!SmallType(t.type) || t.stride < t.rows)
      return false;
    tj.w[tj.n] = t.w;
    tj.type[tj.n] = t.type;
    tj.x[tj.n] = x + static_cast<std::size_t>(tin[tj.n]) * kEmbd;
    tj.y[tj.n] = t.y;
    tj.rows[tj.n] = t.rows;
    tj.xs[tj.n] = I(ldx);
    tj.ys[tj.n] = t.stride;
    ++tj.n;
  }
  kf::Tiny(stream, tj, I(nb));
  return true;
}

// --- mixes
// ------------------------------------------------------------------------

bool AddStates(const float* const* states, std::uint32_t n, kf::MixJob* j) {
  if (n == 0 || n > 8)
    return false;
  for (std::uint32_t i = 0; i < n; ++i)
    j->st[j->n++] = states[i];
  return true;
}

/// AddStates with the states' optional F16 copies (MixJob::sh).
bool AddStates16(const float* const* states, const void* const* states16,
                 std::uint32_t n, kf::MixJob* j) {
  if (!AddStates(states, n, j))
    return false;
  for (std::uint32_t i = 0; i < n; ++i)
    j->sh[i] = states16[i];
  return true;
}

// --- decode attention
// ------------------------------------------------------------

struct AttnFlat {
  const float* proj;
  std::uint32_t ldp;
  const float* qscale;
  const float* rclip;
  const void* bt;
  const float* sink;
  const std::int32_t* pos;
  float* out;
  float* ws_o;
  float* ws_m;
  float* ws_l;
  std::uint32_t ws_tok;
  bool swa;
  std::uint32_t chunk;
  std::uint32_t nsplit;
  float qk_thr;
  float r_thr;
  float tau_floor;
  float tau_alpha;
};

bool MakeAttn(const AttnFlat& f, const kf::SlotEntry* slots, kf::AttnArgs* a) {
  if (f.nsplit == 0 || f.nsplit > 1024 || f.chunk == 0 ||
      !Fit({f.ldp, f.ws_tok, f.chunk}) ||
      static_cast<std::size_t>(f.ws_tok) < 96 * std::size_t{f.nsplit})
    return false;
  a->slot = slots;
  a->pos = f.pos;
  a->q = f.proj;
  a->r = f.proj + 6144;
  a->qscale = f.qscale;
  a->rclip = f.rclip;
  a->bt = f.bt;
  a->sink = f.sink;
  a->gate = f.proj + 3072;
  a->out = f.out;
  a->ws_o = f.ws_o;
  a->ws_m = f.ws_m;
  a->ws_l = f.ws_l;
  a->swa = f.swa ? 1 : 0;
  a->chunk = I(f.chunk);
  a->nsplit = I(f.nsplit);
  a->qk_thr = f.qk_thr;
  a->r_thr = f.r_thr;
  a->tau_floor = f.tau_floor;
  a->tau_alpha = f.tau_alpha;
  a->ldp = I(f.ldp);
  a->ws_tok = I(f.ws_tok);
  return true;
}

// --- loop controllers
// -------------------------------------------------------------

bool MakeCtl(const float* x, std::uint32_t x_step, std::uint32_t xstride,
             const float* msg, std::uint32_t mstride, std::uint32_t jobs,
             std::uint32_t nb, kf::CtlJobs* cj) {
  if (jobs == 0 || jobs > 3 || nb == 0 || (x_step != 0 && x_step != kEmbd) ||
      !Fit({xstride, mstride, nb}))
    return false;
  cj->n = I(jobs);
  for (std::uint32_t j = 0; j < jobs; ++j) {
    cj->x[j] = x + static_cast<std::size_t>(j) * x_step;
    cj->msg[j] = msg + static_cast<std::size_t>(j) * kEmbd;
    cj->xs[j] = I(xstride);
    cj->ms[j] = I(mstride);
  }
  return true;
}

/// MakeCtlP without the input pointers (x and msg): the strides and the
/// inverse RMS.
bool MakeCtlPShape(std::uint32_t x_step, std::uint32_t ldx, std::uint32_t ldm,
                   const float* minv, const float* xinv, std::uint32_t jobs,
                   std::uint32_t t, kf::CtlPJobs* cj) {
  if (jobs == 0 || jobs > 3 || t == 0 || (x_step != 0 && x_step != kEmbd) ||
      !Fit({ldx, ldm, t}))
    return false;
  cj->n = I(jobs);
  for (std::uint32_t j = 0; j < jobs; ++j) {
    kf::CtlPJob& c = cj->j[j];
    c.ldx = I(ldx);
    c.ldm = I(ldm);
    c.minv = minv != nullptr ? minv + static_cast<std::size_t>(j) * t : nullptr;
    c.xinv = xinv != nullptr
                 ? xinv + (x_step != 0 ? static_cast<std::size_t>(j) * t : 0)
                 : nullptr;
  }
  return true;
}

bool MakeCtlP(const float* x, std::uint32_t x_step, std::uint32_t ldx,
              const float* msg, std::uint32_t ldm, const float* minv,
              const float* xinv, std::uint32_t jobs, std::uint32_t t,
              kf::CtlPJobs* cj) {
  if (!MakeCtlPShape(x_step, ldx, ldm, minv, xinv, jobs, t, cj))
    return false;
  for (std::uint32_t j = 0; j < jobs; ++j) {
    cj->j[j].x = x + static_cast<std::size_t>(j) * x_step;
    cj->j[j].msg = msg + static_cast<std::size_t>(j) * kEmbd;
  }
  return true;
}

}  // namespace

// --- kernels.hpp -------------------------------------------------------------

bool MixStates(const float* const* states, const void* const* states16,
               std::uint32_t n, const float* query, std::uint32_t nq,
               std::uint32_t dim, std::uint32_t t_count, float* out, float eps,
               float* inv_out, void* out16, hipStream_t stream) {
  if (n == 0 || n > 8 || nq == 0 || nq > 4 || dim == 0 || t_count == 0 ||
      !Fit({dim, t_count}) || (out == nullptr) == (out16 == nullptr))
    return false;
  // Only the 2304-wide kernel reads or writes F16 rows.
  bool half = out16 != nullptr;
  for (std::uint32_t i = 0; i < n; ++i)
    half = half || states16[i] != nullptr;
  if (half && dim != kEmbd)
    return false;
  kh::MixStates st{};
  for (std::uint32_t i = 0; i < n; ++i) {
    st.h16[st.n] = states16[i];
    st.ptr[st.n++] = states[i];
  }
  kh::Mix(stream, st, query, I(nq), I(dim), I(t_count), out, eps, inv_out,
          out16);
  return true;
}

bool Softcap(float* x, std::size_t n, float cap, hipStream_t stream) {
  // softcap_k's grid: one block of 256 threads per 256 values.
  if (n == 0 || !Fit({n / 256}))
    return false;
  kh::Softcap(stream, x, static_cast<std::int64_t>(n), cap);
  return true;
}

// --- fast.hpp: projections
// ----------------------------------------------------

bool AttnProj(const void* wq, const void* wgate, const void* wrel,
              const void* wk, const void* wv, const float* x,
              std::uint32_t inputs, std::uint32_t ldx, float* y,
              std::uint32_t ldy, std::uint32_t nb, hipStream_t stream) {
  return ProjMulti({wq, wgate, wrel, wk, wv}, {}, x, inputs, ldx, y, ldy, nb,
                   stream);
}

bool AttnProjWindow(const void* wq, const void* wgate, const void* wrel,
                    const void* wk, const void* wv, const void* wsink,
                    int sink_type, const float* x, std::uint32_t inputs,
                    std::uint32_t ldx, float* y, std::uint32_t ldy, float* sink,
                    std::uint32_t sink_stride, std::uint32_t nb,
                    hipStream_t stream) {
  if (!Fit({sink_stride}))
    return false;
  return ProjMulti({wq, wgate, wrel, wk, wv},
                   {{wsink, sink_type, kSinkRows, sink, I(sink_stride)}}, x,
                   inputs, ldx, y, ldy, nb, stream);
}

bool AttnProjGlobal(const void* wq, const void* wgate, const void* wrel,
                    const void* wk, const void* wv, const void* wsink,
                    int sink_type, const void* wkconv, int kconv_type,
                    const void* wvconv, int vconv_type, const float* x,
                    std::uint32_t inputs, std::uint32_t ldx, float* y,
                    std::uint32_t ldy, float* sink, std::uint32_t sink_stride,
                    float* dyn, std::uint32_t dyn_stride, std::uint32_t nb,
                    hipStream_t stream) {
  if (!Fit({sink_stride, dyn_stride}) || dyn_stride < 2 * kConvTapRows)
    return false;
  return ProjMulti(
      {wq, wgate, wrel, wk, wv},
      {{wsink, sink_type, kSinkRows, sink, I(sink_stride)},
       {wkconv, kconv_type, kConvTapRows, dyn, I(dyn_stride)},
       {wvconv, vconv_type, kConvTapRows, dyn + kConvTapRows, I(dyn_stride)}},
      x, inputs, ldx, y, ldy, nb, stream);
}

bool AttnProjMma(const void* wq, const void* wgate, const void* wrel,
                 const void* wk, const void* wv, const void* qa,
                 const float* qs, std::uint32_t inputs, float* y,
                 std::uint32_t ldy, std::uint32_t nb, hipStream_t stream) {
  // Without small projections the WMMA launch does not read x.
  return ProjMma({wq, wgate, wrel, wk, wv}, {}, qa, qs, nullptr, inputs, 0, y,
                 ldy, nb, stream);
}

bool AttnProjMmaWindow(const void* wq, const void* wgate, const void* wrel,
                       const void* wk, const void* wv, const void* wsink,
                       int sink_type, const void* qa, const float* qs,
                       const float* x, std::uint32_t inputs, std::uint32_t ldx,
                       float* y, std::uint32_t ldy, float* sink,
                       std::uint32_t sink_stride, std::uint32_t nb,
                       hipStream_t stream) {
  if (!Fit({sink_stride}))
    return false;
  return ProjMma({wq, wgate, wrel, wk, wv},
                 {{wsink, sink_type, kSinkRows, sink, I(sink_stride)}}, qa, qs,
                 x, inputs, ldx, y, ldy, nb, stream);
}

bool AttnProjMmaGlobal(const void* wq, const void* wgate, const void* wrel,
                       const void* wk, const void* wv, const void* wsink,
                       int sink_type, const void* wkconv, int kconv_type,
                       const void* wvconv, int vconv_type, const void* qa,
                       const float* qs, const float* x, std::uint32_t inputs,
                       std::uint32_t ldx, float* y, std::uint32_t ldy,
                       float* sink, std::uint32_t sink_stride, float* dyn,
                       std::uint32_t dyn_stride, std::uint32_t nb,
                       hipStream_t stream) {
  if (!Fit({sink_stride, dyn_stride}) || dyn_stride < 2 * kConvTapRows)
    return false;
  return ProjMma(
      {wq, wgate, wrel, wk, wv},
      {{wsink, sink_type, kSinkRows, sink, I(sink_stride)},
       {wkconv, kconv_type, kConvTapRows, dyn, I(dyn_stride)},
       {wvconv, vconv_type, kConvTapRows, dyn + kConvTapRows, I(dyn_stride)}},
      qa, qs, x, inputs, ldx, y, ldy, nb, stream);
}

bool GemvQ8(std::uint32_t k, const void* w, const float* x, float* y,
            std::uint32_t m, float softcap, std::uint32_t nb,
            hipStream_t stream) {
  if ((k != 2304 && k != 3072) || m == 0 || nb == 0 || nb > 8 || !Fit({m}))
    return false;
  kf::GemvQ8(stream, I(k), w, x, y, I(m), softcap, I(nb));
  return true;
}

bool QuantRows(std::uint32_t k, const float* x, std::uint32_t per,
               std::uint32_t ldt, std::uint32_t nb, void* qa, float* qs,
               hipStream_t stream) {
  if ((k != 2304 && k != 3072) || per == 0 || nb == 0 ||
      !Fit({ldt, std::size_t{nb} * per}))
    return false;
  kf::QuantRows(stream, I(k), x, I(per), I(ldt), I(nb), qa, qs);
  return true;
}

bool GemvMma(std::uint32_t k, const void* w, const void* qa, const float* qs,
             float* y, std::uint32_t m, float softcap, std::uint32_t nb,
             hipStream_t stream) {
  if ((k != 2304 && k != 3072) || m == 0 || nb == 0 || !Fit({m, nb}))
    return false;
  kf::GemvMma(stream, I(k), w, qa, qs, y, I(m), softcap, I(nb));
  return true;
}

bool TinyWindow(const void* wsink, int sink_type, const float* x,
                std::uint32_t inputs, std::uint32_t ldx, float* sink,
                std::uint32_t sink_stride, std::uint32_t nb,
                hipStream_t stream) {
  if (!Fit({sink_stride}))
    return false;
  return Tiny3({{wsink, sink_type, kSinkRows, sink, I(sink_stride)}}, x, inputs,
               ldx, nb, stream);
}

bool TinyGlobal(const void* wsink, int sink_type, const void* wkconv,
                int kconv_type, const void* wvconv, int vconv_type,
                const float* x, std::uint32_t inputs, std::uint32_t ldx,
                float* sink, std::uint32_t sink_stride, float* dyn,
                std::uint32_t dyn_stride, std::uint32_t nb,
                hipStream_t stream) {
  if (!Fit({sink_stride, dyn_stride}) || dyn_stride < 2 * kConvTapRows)
    return false;
  return Tiny3(
      {{wsink, sink_type, kSinkRows, sink, I(sink_stride)},
       {wkconv, kconv_type, kConvTapRows, dyn, I(dyn_stride)},
       {wvconv, vconv_type, kConvTapRows, dyn + kConvTapRows, I(dyn_stride)}},
      x, inputs, ldx, nb, stream);
}

// --- fast.hpp: router and experts
// ---------------------------------------------

bool Router(const float* w, const float* bias, const float* x, float* logit_ws,
            std::uint32_t* counter, std::int32_t* ids, float* wts, float rscale,
            std::uint32_t nb, hipStream_t stream) {
  if (nb == 0 || nb > 65535)
    return false;
  kf::Router(stream, w, bias, x, logit_ws, reinterpret_cast<unsigned*>(counter),
             ids, wts, rscale, I(nb), false);
  return true;
}

bool RouterBf16(const void* w, const float* bias, const float* x,
                float* logit_ws, std::uint32_t* counter, std::int32_t* ids,
                float* wts, float rscale, std::uint32_t nb,
                hipStream_t stream) {
  if (nb == 0 || nb > 65535)
    return false;
  kf::Router(stream, w, bias, x, logit_ws, reinterpret_cast<unsigned*>(counter),
             ids, wts, rscale, I(nb), true);
  return true;
}

bool MoeGu(const void* w, int type, const float* escale, const float* x,
           const std::int32_t* ids, float* a, float beta, float lb,
           std::uint32_t nb, hipStream_t stream) {
  const int fmt = ExpertFormat(type);
  if (fmt < 0 || !Situ(beta, lb) || nb == 0 || nb > 8192)
    return false;
  kf::MoeGu(stream, fmt, w, escale, x, ids, a, kFf, beta, lb, I(nb));
  return true;
}

bool MoeDownE(const void* w, int type, const float* escale, const float* a,
              const std::int32_t* ids, const float* wts, float* yp,
              std::uint32_t nb, hipStream_t stream) {
  const int fmt = ExpertFormat(type);
  if (fmt < 0 || nb == 0 || nb > 8192)
    return false;
  kf::MoeDownE(stream, fmt, w, escale, a, ids, wts, yp, kEmbd, I(nb));
  return true;
}

bool MoeGuDown(const void* wgu, int gu_type, const float* gscale,
               const void* wd, int d_type, const float* dscale, const float* x,
               const std::int32_t* ids, const float* wts, float* a, float* yp,
               std::uint32_t* cnt, float beta, float lb, std::uint32_t nb,
               hipStream_t stream) {
  if (gu_type != kTypeNvfp4 || d_type != kTypeNvfp4 || !Situ(beta, lb) ||
      nb == 0 || nb > 8192)
    return false;
  return kf::MoeGuDown(stream, kf::kFmtNvfp4, wgu, gscale, wd, dscale, x, ids,
                       wts, a, yp, reinterpret_cast<unsigned*>(cnt), kFf, kEmbd,
                       beta, lb, I(nb));
}

namespace {
kf::MoeGroups Groups(const std::int32_t* groups, std::uint32_t pairs,
                     const void* qx) {
  auto* g = const_cast<std::int32_t*>(groups);
  kf::MoeGroups out{};
  out.sorted = g;
  out.ue = g + pairs;
  out.ub = out.ue + kExperts;
  out.un = out.ub + kExperts;
  out.nd = out.un + kExperts;
  out.qx = const_cast<void*>(qx);
  return out;
}
}  // namespace

bool MoeRouteGroup(const std::int32_t* ids, std::int32_t* groups,
                   std::uint32_t pairs, hipStream_t stream) {
  if (pairs == 0 || !Fit({std::size_t{pairs} + kGroupTail}))
    return false;
  kf::MoeRouteGroup(stream, ids, I(pairs), Groups(groups, pairs, nullptr));
  return true;
}

bool MoeQuantGrouped(bool nvfp4, const float* x, std::uint32_t nv,
                     std::uint32_t k, void* qx, hipStream_t stream) {
  if ((k != 2304 && k != 1152) || nv == 0 || !Fit({std::size_t{nv} * k}))
    return false;
  kf::MoeGroups g{};
  g.qx = qx;
  kf::MoeQuantGrouped(stream, nvfp4 ? kf::kFmtNvfp4 : kf::kFmtQ8, x, I(nv),
                      I(k), g);
  return true;
}

bool MoeGuGrouped(const void* w, int type, const float* escale,
                  const std::int32_t* ids, const std::int32_t* groups,
                  const void* qx, float* a, std::uint32_t pairs,
                  std::uint32_t slots, float beta, float lb,
                  hipStream_t stream) {
  (void)ids;  // the contract's proof that `groups` comes from these IDs
  const int fmt = ExpertFormat(type);
  if (fmt < 0 || !Situ(beta, lb) || pairs == 0 || slots == 0 ||
      !Fit({pairs, slots}))
    return false;
  kf::MoeGuGrouped(stream, fmt, w, escale, Groups(groups, pairs, qx), I(slots),
                   a, kFf, beta, lb);
  return true;
}

bool MoeDownGrouped(const void* w, int type, const float* escale,
                    const std::int32_t* ids, const std::int32_t* groups,
                    const void* qx, const float* wts, float* yp,
                    std::uint32_t pairs, std::uint32_t slots,
                    hipStream_t stream) {
  (void)ids;
  const int fmt = ExpertFormat(type);
  if (fmt < 0 || pairs == 0 || slots == 0 || !Fit({pairs, slots}))
    return false;
  kf::MoeDownGrouped(stream, fmt, w, escale, Groups(groups, pairs, qx),
                     I(slots), wts, yp, kEmbd);
  return true;
}

bool Touch(const void* const* ranges, const std::size_t* bytes,
           std::uint32_t count, std::uint32_t blocks, hipStream_t stream) {
  if (count > static_cast<std::uint32_t>(kf::TouchList::kMax) || blocks == 0 ||
      !Fit({blocks}))
    return false;
  kf::TouchList l;
  for (std::uint32_t i = 0; i < count; ++i)
    l.Add(ranges[i], bytes[i]);
  kf::TouchN(stream, l, I(blocks));
  return true;
}

// --- fast.hpp: mixes, norms, loop controllers --------------------------------

bool MixRows(const float* const* states, const void* const* states16,
             std::uint32_t n, const float* query, std::uint32_t nq, float* out0,
             float* out1, float* out2, void* half0, void* half1, void* half2,
             const float* nw0, const float* nw1, const float* nw2,
             std::uint32_t ntok, float eps, hipStream_t stream) {
  float* const out[3] = {out0, out1, out2};
  void* const half[3] = {half0, half1, half2};
  const float* const nw[3] = {nw0, nw1, nw2};
  kf::MixJob j{};
  if (nq == 0 || nq > 3 || ntok == 0 || ntok > 65535 ||
      !AddStates16(states, states16, n, &j))
    return false;
  // Every query writes its own rows (F32, F16 or both); none is left for
  // `out`.
  for (std::uint32_t q = 0; q < 3; ++q)
    if ((q < nq) != (out[q] != nullptr || half[q] != nullptr) ||
        (q >= nq && nw[q] != nullptr))
      return false;
  j.query = query;
  j.out = nullptr;
  j.nq = I(nq);
  j.ntok = I(ntok);
  for (std::uint32_t q = 0; q < nq; ++q) {
    j.outq[q] = out[q];
    j.outh[q] = half[q];
    j.nw[q] = nw[q];
  }
  kf::Mix(stream, j, eps);
  return true;
}

bool MixOut(const float* const* states, std::uint32_t n, const float* query,
            std::uint32_t nq, float* out, std::uint32_t ostride,
            const float* nw0, const float* nw1, const float* nw2,
            std::uint32_t ntok, float eps, hipStream_t stream) {
  const float* const nw[3] = {nw0, nw1, nw2};
  kf::MixJob j{};
  if (nq == 0 || ntok == 0 || ntok > 65535 || !Fit({ostride}) ||
      std::size_t{ostride} < std::size_t{nq} * kEmbd ||
      !AddStates(states, n, &j))
    return false;
  for (std::uint32_t q = nq; q < 3; ++q)
    if (nw[q] != nullptr)
      return false;
  j.query = query;
  j.out = out;
  j.ostride = I(ostride);
  j.nq = I(nq);
  j.ntok = I(ntok);
  for (std::uint32_t q = 0; q < 3 && q < nq; ++q)
    j.nw[q] = nw[q];
  kf::Mix(stream, j, eps);
  return true;
}

namespace {
/// The ConvResid arguments of one launch; false for an unsupported geometry.
/// With `capture` (verification) `slot_rows` holds each row's index among its
/// session's rows.
bool MakeConvResid(const float* x, std::uint32_t parts, const float* w,
                   std::uint32_t conv_off, float scale, float* cur, float* blk,
                   float* capture, const kf::SlotEntry* slots,
                   const std::int32_t* slot_rows, const float* steer_v,
                   const float* steer_scale, float steer_coefficient,
                   bool steer_ablate, kf::ConvResidArgs* a) {
  if ((parts != 1 && parts != 8) || conv_off > 6656 - kEmbd ||
      (capture != nullptr && slot_rows == nullptr))
    return false;
  // A steered verification reads its rows' pre-pass scales.
  if (steer_v != nullptr && steer_scale == nullptr && capture != nullptr)
    return false;
  a->steer_v = steer_v;
  a->steer_scale = steer_v != nullptr ? steer_scale : nullptr;
  a->steer_coefficient = steer_coefficient;
  a->steer_ablate = steer_ablate ? 1 : 0;
  a->x = x;
  a->w = w;
  a->slot = slots;
  a->conv_off = I(conv_off);
  a->scale = scale;
  a->cur = cur;
  a->blk = blk;
  a->nsum = parts == 8 ? 8 : 0;
  a->cap = capture;
  a->ri = capture != nullptr ? slot_rows : nullptr;
  return true;
}
}  // namespace

bool MixConvResid(const float* st0, const float* st1, const float* st2,
                  const float* st3, const float* st4, const float* st5,
                  const float* query, float* out, std::uint32_t ostride,
                  const float* nw, const float* x, std::uint32_t parts,
                  const float* w, std::uint32_t conv_off, float scale,
                  float* cur, float* blk, float* capture,
                  const kf::SlotEntry* slots, const std::int32_t* slot_rows,
                  std::uint32_t ntok, float eps, const float* steer_v,
                  const float* steer_scale, float steer_coefficient,
                  bool steer_ablate, hipStream_t stream) {
  const float* const given[6] = {st0, st1, st2, st3, st4, st5};
  kf::MixJob j{};
  bool gap = false;
  for (const float* p : given) {
    if (p == nullptr) {
      gap = true;
    } else {
      if (gap)
        return false;  // the states are a prefix of st0..st5
      j.st[j.n++] = p;
    }
  }
  if (blk != nullptr)
    j.st[j.n++] = blk;
  j.st[j.n++] = cur;
  if (ntok == 0 || ntok > kMaxRows || !Fit({ostride}) || ostride < kEmbd)
    return false;
  if (!MakeConvResid(x, parts, w, conv_off, scale, cur, blk, capture, slots,
                     slot_rows, steer_v, steer_scale, steer_coefficient,
                     steer_ablate, &j.cr))
    return false;
  j.has_cr = 1;
  j.query = query;
  j.out = out;
  j.ostride = I(ostride);
  j.nq = 1;
  j.ntok = I(ntok);
  j.nw[0] = nw;
  kf::Mix(stream, j, eps);
  return true;
}

bool ConvResid(const float* x, std::uint32_t parts, const float* w,
               std::uint32_t conv_off, float scale, float* cur, float* blk,
               float* capture, const kf::SlotEntry* slots,
               const std::int32_t* slot_rows, std::uint32_t rows,
               const float* steer_v, const float* steer_scale,
               float steer_coefficient, bool steer_ablate,
               hipStream_t stream) {
  kf::ConvResidArgs a{};
  if (rows == 0 || rows > kMaxRows ||
      !MakeConvResid(x, parts, w, conv_off, scale, cur, blk, capture, slots,
                     slot_rows, steer_v, steer_scale, steer_coefficient,
                     steer_ablate, &a))
    return false;
  kf::ConvResid(stream, a, I(rows));
  return true;
}

bool ConvResidSteerScales(const float* x, std::uint32_t parts,
                          const float* steer_v, float steer_coefficient,
                          bool steer_ablate, float* scales, std::uint32_t rows,
                          hipStream_t stream) {
  if (rows == 0 || rows > kMaxRows || (parts != 1 && parts != 8))
    return false;
  kf::ConvResidArgs a{};
  a.x = x;
  a.nsum = parts == 8 ? 8 : 0;
  a.steer_v = steer_v;
  a.steer_coefficient = steer_coefficient;
  a.steer_ablate = steer_ablate ? 1 : 0;
  kf::ConvResidSteerScales(stream, a, I(rows), scales);
  return true;
}

bool CommitVerifyConv(const kf::SlotEntry* table, const float* capture,
                      std::uint32_t keep, std::uint32_t row0,
                      hipStream_t stream) {
  constexpr auto kRows = static_cast<std::uint32_t>(kf::kVerifyRows);
  if (keep > kRows || row0 > kRows - keep)
    return false;
  kf::CommitVerifyConv(stream, table, capture, I(keep), I(row0));
  return true;
}

bool RmsJobs(const float* x, std::uint32_t xstride, const float* const* w,
             std::uint32_t jobs, float* out, std::uint32_t ostride,
             std::uint32_t nb, float eps, hipStream_t stream) {
  if (jobs == 0 || jobs > 3 || nb == 0 || nb > 65535 ||
      !Fit({xstride, ostride}))
    return false;
  kf::NormJobs nj{};
  nj.n = I(jobs);
  for (std::uint32_t j = 0; j < jobs; ++j) {
    nj.x[j] = x;
    nj.w[j] = w[j];
    nj.out[j] = out + static_cast<std::size_t>(j) * kEmbd;
    nj.xs[j] = I(xstride);
    nj.os[j] = I(ostride);
  }
  kf::Rms(stream, nj, eps, I(nb));
  return true;
}

bool CtlGate(const float* x, std::uint32_t x_step, std::uint32_t xstride,
             const float* msg, std::uint32_t mstride, const float* const* down,
             std::uint32_t jobs, float* g64, std::uint32_t gstride,
             std::uint32_t nb, float eps, hipStream_t stream) {
  kf::CtlJobs cj{};
  if (!MakeCtl(x, x_step, xstride, msg, mstride, jobs, nb, &cj) ||
      !Fit({gstride}))
    return false;
  cj.half = 0;
  for (std::uint32_t j = 0; j < jobs; ++j) {
    cj.down[j] = down[j];
    cj.g64[j] = g64 + static_cast<std::size_t>(j) * 64;
    cj.gs[j] = I(gstride);
  }
  kf::CtlGate(stream, cj, eps, I(nb));
  return true;
}

bool CtlGateBf16(const float* x, std::uint32_t x_step, std::uint32_t xstride,
                 const float* msg, std::uint32_t mstride,
                 const void* const* down, std::uint32_t jobs, float* g64,
                 std::uint32_t gstride, std::uint32_t nb, float eps,
                 hipStream_t stream) {
  kf::CtlJobs cj{};
  if (!MakeCtl(x, x_step, xstride, msg, mstride, jobs, nb, &cj) ||
      !Fit({gstride}))
    return false;
  cj.half = 1;
  for (std::uint32_t j = 0; j < jobs; ++j) {
    cj.down[j] = down[j];
    cj.g64[j] = g64 + static_cast<std::size_t>(j) * 64;
    cj.gs[j] = I(gstride);
  }
  kf::CtlGate(stream, cj, eps, I(nb));
  return true;
}

namespace {
bool ApplyRms(kf::CtlJobs& cj, const float* g64, std::uint32_t gstride,
              const float* const* nw, std::uint32_t jobs, float* ctl,
              std::uint32_t cstride, float* norm, std::uint32_t nstride,
              std::uint32_t* cnt, std::uint32_t nb, float eps,
              hipStream_t stream) {
  if (!Fit({gstride, cstride, nstride}))
    return false;
  kf::NormJobs nj{};
  nj.n = I(jobs);
  for (std::uint32_t j = 0; j < jobs; ++j) {
    cj.g64[j] = const_cast<float*>(g64) + static_cast<std::size_t>(j) * 64;
    cj.gs[j] = I(gstride);
    cj.out[j] = ctl + static_cast<std::size_t>(j) * kEmbd;
    cj.os[j] = I(cstride);
    nj.x[j] = cj.out[j];
    nj.w[j] = nw[j];
    nj.out[j] = norm + static_cast<std::size_t>(j) * kEmbd;
    nj.xs[j] = I(cstride);
    nj.os[j] = I(nstride);
  }
  kf::CtlApplyRms(stream, cj, nj, reinterpret_cast<unsigned*>(cnt), eps, I(nb));
  return true;
}
}  // namespace

bool CtlApplyRms(const float* x, std::uint32_t x_step, std::uint32_t xstride,
                 const float* msg, std::uint32_t mstride, const float* g64,
                 std::uint32_t gstride, const float* const* gain,
                 const float* const* forget, const float* const* nw,
                 std::uint32_t jobs, float* ctl, std::uint32_t cstride,
                 float* norm, std::uint32_t nstride, std::uint32_t* cnt,
                 std::uint32_t nb, float eps, hipStream_t stream) {
  kf::CtlJobs cj{};
  if (!MakeCtl(x, x_step, xstride, msg, mstride, jobs, nb, &cj))
    return false;
  cj.half = 0;
  for (std::uint32_t j = 0; j < jobs; ++j) {
    cj.gain[j] = gain[j];
    cj.forget[j] = forget[j];
  }
  return ApplyRms(cj, g64, gstride, nw, jobs, ctl, cstride, norm, nstride, cnt,
                  nb, eps, stream);
}

bool CtlApplyRmsBf16(const float* x, std::uint32_t x_step,
                     std::uint32_t xstride, const float* msg,
                     std::uint32_t mstride, const float* g64,
                     std::uint32_t gstride, const void* const* gain,
                     const void* const* forget, const float* const* nw,
                     std::uint32_t jobs, float* ctl, std::uint32_t cstride,
                     float* norm, std::uint32_t nstride, std::uint32_t* cnt,
                     std::uint32_t nb, float eps, hipStream_t stream) {
  kf::CtlJobs cj{};
  if (!MakeCtl(x, x_step, xstride, msg, mstride, jobs, nb, &cj))
    return false;
  cj.half = 1;
  for (std::uint32_t j = 0; j < jobs; ++j) {
    cj.gain[j] = gain[j];
    cj.forget[j] = forget[j];
  }
  return ApplyRms(cj, g64, gstride, nw, jobs, ctl, cstride, norm, nstride, cnt,
                  nb, eps, stream);
}

// --- fast.hpp: decode attention
// ------------------------------------------------

bool KvPrep(const float* kv, std::uint32_t ld, const float* dyn,
            std::uint32_t ldd, const float* wk, const float* wv,
            const std::int32_t* pos, float scale, float qk_thr, float eps,
            float* capture, const kf::SlotEntry* slots,
            const std::int32_t* slot_rows, std::uint32_t rows,
            hipStream_t stream) {
  // Verification only: the histories are read, the inputs captured.
  if (!Fit({ld, ldd}) || rows == 0 || rows > kMaxRows || capture == nullptr ||
      slot_rows == nullptr)
    return false;
  kf::KvPrepArgs a{};
  a.k = kv;
  a.v = kv + 1024;
  a.dk = dyn;
  a.dv = dyn != nullptr ? dyn + 32 : nullptr;
  a.wk = wk;
  a.wv = wv;
  a.slot = slots;
  a.conv_off_k = kConvOffK;
  a.conv_off_v = kConvOffV;
  a.pos = pos;
  a.scale = scale;
  a.qk_thr = qk_thr;
  a.eps = eps;
  a.ld = I(ld);
  a.ldd = I(ldd);
  a.cap = capture;
  a.ri = slot_rows;
  kf::KvPrep(stream, a, I(rows));
  return true;
}

bool AttnDecode(const float* proj, std::uint32_t ldp, const float* qscale,
                const float* rclip, const void* bt, const float* sink,
                const std::int32_t* pos, float* out, float* ws_o, float* ws_m,
                float* ws_l, std::uint32_t ws_tok, bool swa,
                std::uint32_t chunk, std::uint32_t nsplit, float qk_thr,
                float r_thr, float tau_floor, float tau_alpha,
                const kf::SlotEntry* slots, std::uint32_t rows,
                hipStream_t stream) {
  kf::AttnArgs a{};
  if (rows == 0 || rows > kMaxRows ||
      !MakeAttn(
          {proj, ldp, qscale, rclip, bt, sink, pos, out, ws_o, ws_m, ws_l,
           ws_tok, swa, chunk, nsplit, qk_thr, r_thr, tau_floor, tau_alpha},
          slots, &a))
    return false;
  kf::AttnDecode(stream, a, I(rows));
  return true;
}

bool AttnDecodeRows(const float* proj, std::uint32_t ldp, const float* qscale,
                    const float* rclip, const void* bt, const float* sink,
                    const std::int32_t* pos, float* out, float* ws_o,
                    float* ws_m, float* ws_l, std::uint32_t ws_tok,
                    std::uint32_t nsplit, float qk_thr, float r_thr,
                    float tau_floor, float tau_alpha,
                    const kf::SlotEntry* slots, std::uint32_t rows,
                    hipStream_t stream) {
  // Up to two groups of five rows (fast::AttnDecodeRows).
  kf::AttnArgs a{};
  // The global-visit kernel: the chunk follows each row's position.
  if (rows == 0 || rows > 10 ||
      !MakeAttn({proj, ldp, qscale, rclip, bt, sink, pos, out, ws_o, ws_m, ws_l,
                 ws_tok, false, 1, nsplit, qk_thr, r_thr, tau_floor, tau_alpha},
                slots, &a))
    return false;
  kf::AttnDecodeRows(stream, a, I(rows));
  return true;
}

bool AttnDecodeSegs(const float* proj, std::uint32_t ldp, const float* qscale,
                    const float* rclip, const void* bt, const float* sink,
                    const std::int32_t* pos, float* out, float* ws_o,
                    float* ws_m, float* ws_l, std::uint32_t ws_tok,
                    std::uint32_t nsplit, float qk_thr, float r_thr,
                    float tau_floor, float tau_alpha,
                    const kf::SlotEntry* slots, const std::int32_t* slot_rows,
                    std::uint32_t rows, hipStream_t stream) {
  kf::AttnArgs a{};
  if (rows == 0 || rows > kMaxRows ||
      !MakeAttn({proj, ldp, qscale, rclip, bt, sink, pos, out, ws_o, ws_m, ws_l,
                 ws_tok, false, 1, nsplit, qk_thr, r_thr, tau_floor, tau_alpha},
                slots, &a))
    return false;
  kf::AttnDecodeSegs(stream, a, I(rows), slot_rows);
  return true;
}

bool KvAttnDecode(const float* proj, std::uint32_t ldp, const float* dyn,
                  std::uint32_t ldd, const float* wk, const float* wv,
                  float scale, float eps, const float* qscale,
                  const float* rclip, const void* bt, const float* sink,
                  const std::int32_t* pos, float* out, float* ws_o, float* ws_m,
                  float* ws_l, std::uint32_t ws_tok, bool swa,
                  std::uint32_t chunk, std::uint32_t nsplit, float qk_thr,
                  float r_thr, float tau_floor, float tau_alpha,
                  const kf::SlotEntry* slots, std::uint32_t rows,
                  hipStream_t stream) {
  kf::AttnArgs a{};
  // A session per row: each row writes its session's K/V and histories.
  if (!Fit({ldd}) || rows == 0 || rows > kMaxRows ||
      !MakeAttn(
          {proj, ldp, qscale, rclip, bt, sink, pos, out, ws_o, ws_m, ws_l,
           ws_tok, swa, chunk, nsplit, qk_thr, r_thr, tau_floor, tau_alpha},
          slots, &a))
    return false;
  kf::KvPrepArgs kv{};
  kv.k = proj + 6528;
  kv.v = proj + 7552;
  kv.dk = dyn;
  kv.dv = dyn != nullptr ? dyn + 32 : nullptr;
  kv.wk = wk;
  kv.wv = wv;
  kv.slot = slots;
  kv.conv_off_k = kConvOffK;
  kv.conv_off_v = kConvOffV;
  kv.pos = pos;
  kv.scale = scale;
  kv.qk_thr = qk_thr;
  kv.eps = eps;
  kv.ld = I(ldp);
  kv.ldd = I(ldd);
  kf::KvAttnDecode(stream, kv, a, I(rows));
  return true;
}

bool RowsLinearSample(const float* logits, std::uint32_t rows,
                      std::uint32_t vocab, const float* temp,
                      const float* min_p, const std::uint64_t* u,
                      std::uint64_t* ws, std::int32_t* out,
                      hipStream_t stream) {
  if (rows == 0 || rows > 65535 || vocab == 0 || !Fit({vocab}))
    return false;
  kf::LinearSampleArgs a{};
  a.logits = logits;
  a.rows = I(rows);
  a.vocab = I(vocab);
  a.temp = temp;
  a.min_p = min_p;
  a.u = reinterpret_cast<const double*>(u);
  a.ws = reinterpret_cast<double*>(ws);
  a.out = out;
  kf::RowsLinearSample(stream, a);
  return true;
}

// --- fast.hpp: prefill
// ---------------------------------------------------------

namespace {
/// DenseItemsOf's layout: the count, then `slots` experts, first rows and
/// row counts.
kf::GemmItems DenseItems(const std::int32_t* items, std::uint32_t slots,
                         std::uint32_t tile) {
  auto* it = const_cast<std::int32_t*>(items);
  return {it,
          it + 1,
          it + 1 + slots,
          it + 1 + 2 * std::size_t{slots},
          I(slots),
          I(tile)};
}

/// Rows of W a dense GEMM's tile takes: 64 (64-token items) or 128.
std::uint32_t DenseRows(std::uint32_t tile) {
  return tile == 64 ? 64 : 128;
}

/// fast.hip's k_gemm_items, for the 256-token items DenseItemsOf refuses.
__global__ void k_dense_items(int m, int tile, int* it, int slots) {
  const int i = threadIdx.x, n = (m + tile - 1) / tile;
  if (i == 0)
    it[0] = n;
  if (i < n) {
    it[1 + i] = 0;
    it[1 + slots + i] = tile * i;
    it[1 + 2 * slots + i] = min(tile, m - tile * i);
  }
}
}  // namespace

bool GemmDense(const void* w, std::uint32_t m, std::uint32_t k, const void* ah,
               float* out, const std::int32_t* items, std::uint32_t tokens,
               std::uint32_t tile, hipStream_t stream) {
  if ((tile != 64 && tile != 128 && tile != 256) || m == 0 ||
      m % DenseRows(tile) != 0 ||
      (k != 2304 && k != 3072 && (k != 9216 || tile != 64)) || tokens == 0 ||
      !Fit({m}))
    return false;
  const std::uint32_t slots = (tokens + tile - 1) / tile;
  if (slots > 1024)
    return false;
  kf::GemmDense(stream, w, I(m), I(k), ah, out, DenseItems(items, slots, tile));
  return true;
}

bool GemmDenseMulti(const void* w0, std::uint32_t m0, const void* ah0,
                    float* out0, const void* w1, std::uint32_t m1,
                    const void* ah1, float* out1, const void* w2,
                    std::uint32_t m2, const void* ah2, float* out2,
                    const void* w3, std::uint32_t m3, const void* ah3,
                    float* out3, const void* w4, std::uint32_t m4,
                    const void* ah4, float* out4, const std::int32_t* items,
                    std::uint32_t tokens, std::uint32_t tile,
                    hipStream_t stream) {
  const kf::DenseJob jobs[5] = {{w0, I(m0), ah0, out0},
                                {w1, I(m1), ah1, out1},
                                {w2, I(m2), ah2, out2},
                                {w3, I(m3), ah3, out3},
                                {w4, I(m4), ah4, out4}};
  if (tile != 256 || tokens == 0)
    return false;
  for (const std::uint32_t m : {m0, m1, m2, m3, m4})
    if (m == 0 || m % 128 != 0 || !Fit({m}))
      return false;
  const std::uint32_t slots = (tokens + tile - 1) / tile;
  if (slots > 1024)
    return false;
  kf::GemmDenseMulti(stream, jobs, 5, DenseItems(items, slots, tile));
  return true;
}

void GemmDenseItems(std::int32_t* items, std::uint32_t tokens,
                    std::uint32_t tile, hipStream_t stream) {
  // The contract keeps tile at 64, 128 or 256 and ceil(tokens / tile) <=
  // 1024.
  const std::uint32_t slots = (tokens + tile - 1) / tile;
  if (tile == 256) {
    k_dense_items<<<1, slots, 0, stream>>>(I(tokens), I(tile), items,
                                            I(slots));
    return;
  }
  kf::DenseItemsOf(stream, I(tokens), I(tile), items, I(slots));
}

std::size_t MoeRouteWords(std::uint32_t p, std::uint32_t tile) {
  const std::size_t items = (std::size_t{p} + tile - 1) / tile + kExperts;
  return 386 + 3 * items + 2 * std::size_t{p};
}

namespace {
/// fast::MoeWs over `route` (MoeRouteWords) and `posw`.
kf::MoeWs RouteWs(const std::int32_t* route, const float* posw, std::uint32_t p,
                  std::uint32_t tile, int* max_items) {
  auto* r = const_cast<std::int32_t*>(route);
  const std::size_t items = (std::size_t{p} + tile - 1) / tile + kExperts;
  kf::MoeWs ws{};
  ws.cnt = r;
  ws.goff = r + 128;
  ws.fill = r + 257;
  ws.nitems = r + 385;
  ws.item_e = r + 386;
  ws.item_start = ws.item_e + items;
  ws.item_n = ws.item_start + items;
  ws.postok = ws.item_n + items;
  ws.pair = ws.postok + p;
  ws.posw = const_cast<float*>(posw);
  *max_items = I(items);
  return ws;
}

bool RouteGeometry(std::uint32_t p, std::uint32_t tile) {
  return (tile == 32 || tile == 64 || tile == 128 || tile == 256) && p != 0 &&
         p % 8 == 0 && Fit({MoeRouteWords(p, tile)});
}
}  // namespace

bool MoeRoute(const std::int32_t* ids, const float* wts, std::int32_t* route,
              float* posw, std::uint32_t p, std::uint32_t tile,
              hipStream_t stream) {
  if (!RouteGeometry(p, tile))
    return false;
  int max_items = 0;
  const kf::MoeWs ws = RouteWs(route, posw, p, tile, &max_items);
  kf::MoeRoute(stream, ids, wts, I(p), I(tile), ws);
  return true;
}

bool MoeGuPrefill(const void* w, int type, const float* escale, const void* ah,
                  void* act16, const std::int32_t* ids,
                  const std::int32_t* route, std::uint32_t p,
                  std::uint32_t tile, float beta, float lb,
                  hipStream_t stream) {
  (void)ids;  // the contract's proof that `route` comes from these IDs
  const int fmt = ExpertFormat(type);
  if (fmt < 0 || !Situ(beta, lb) || !RouteGeometry(p, tile))
    return false;
  int max_items = 0;
  const kf::MoeWs ws = RouteWs(route, nullptr, p, tile, &max_items);
  kf::MoeGuPrefill(stream, fmt, I(tile), w, escale, ah, act16, ws, max_items,
                   beta, lb, kFf);
  return true;
}

bool MoeDownPrefill(const void* w, int type, const float* escale,
                    const void* act16, void* pairs, const std::int32_t* ids,
                    const std::int32_t* route, const float* posw,
                    std::uint32_t p, std::uint32_t tile, hipStream_t stream) {
  (void)ids;
  const int fmt = ExpertFormat(type);
  if (fmt < 0 || !RouteGeometry(p, tile))
    return false;
  int max_items = 0;
  const kf::MoeWs ws = RouteWs(route, posw, p, tile, &max_items);
  // Gufo's float* `ye`, which the kernel writes as F16 rows.
  kf::MoeDownPrefill(stream, fmt, I(tile), w, escale, act16,
                     static_cast<float*>(pairs), ws, max_items, kEmbd);
  return true;
}

void MoeTail(const void* pairs, float* state, const float* w, float* cur,
             int t, int c, float scale, const float* sw, const float* sv,
             const float* ss, hipStream_t stream) {
  kf::MoeTail(stream, static_cast<const float*>(pairs), state, w, cur, t, c,
              scale, sw, sv, ss);
}

void MoeTailStateCapture(const void* pairs, const float* old_state,
                         float* dst_state, int t, int c, const float* sw,
                         const float* sv, const float* ss,
                         hipStream_t stream) {
  kf::MoeTailStateCapture(stream, static_cast<const float*>(pairs), old_state,
                          dst_state, t, c, sw, sv, ss);
}

bool AttnPrefill(std::uint32_t n, std::uint32_t pos0, std::uint32_t cap,
                 bool swa, const float* kraw, const float* vraw,
                 const float* conv, const float* kw, const float* vw,
                 const float* kdyn, const float* vdyn, float conv_scale,
                 const float* q, const float* r, const float* qscale,
                 const float* rclip, void* kc, void* vc, void* qn, float* rn,
                 const void* bt, const float* sink, const float* gate,
                 float* out, void* out16, float qk_thr, float r_thr, float eps,
                 float tau_floor, float tau_alpha, std::uint32_t qfrom,
                 hipStream_t stream) {
  // Positions stay below 2^30 (as in decode); either output is written; one
  // query row at least.
  if (n == 0 || cap == 0 || !Fit({cap}) || n > (1U << 30) ||
      pos0 > (1U << 30) - n || (kdyn == nullptr) != (vdyn == nullptr) ||
      (out == nullptr && out16 == nullptr) || qfrom >= n)
    return false;
  kf::PrefillAttn a{};
  a.n = I(n);
  a.pos0 = I(pos0);
  a.cap = I(cap);
  a.swa = swa ? 1 : 0;
  a.kraw = kraw;
  a.vraw = vraw;
  a.kst = conv + kConvOffK * 3;
  a.vst = conv + kConvOffV * 3;
  a.kw = kw;
  a.vw = vw;
  a.kdyn = kdyn;
  a.vdyn = vdyn;
  a.conv_scale = conv_scale;
  a.q = q;
  a.r = r;
  a.qscale = qscale;
  a.rclip = rclip;
  a.kc = kc;
  a.vc = vc;
  a.qn = qn;
  a.rn = rn;
  a.bt = bt;
  a.sink = sink;
  a.gate = gate;
  a.out = out;
  a.out16 = out16;
  a.qk_thr = qk_thr;
  a.r_thr = r_thr;
  a.eps = eps;
  a.tau_floor = tau_floor;
  a.tau_alpha = tau_alpha;
  a.qfrom = I(qfrom);
  kf::AttnPrefill(stream, a);
  return true;
}

bool CtlPrefill(const float* x, std::uint32_t x_step, std::uint32_t ldx,
                const float* msg, std::uint32_t ldm, const float* minv,
                const float* xinv, const float* const* down,
                const float* const* gain, const float* const* forget,
                float* const* g64, float* const* out, std::uint32_t jobs,
                std::uint32_t t, float eps, hipStream_t stream) {
  kf::CtlPJobs cj{};
  if (!MakeCtlP(x, x_step, ldx, msg, ldm, minv, xinv, jobs, t, &cj))
    return false;
  for (std::uint32_t j = 0; j < jobs; ++j) {
    cj.j[j].down = down[j];
    cj.j[j].gain = gain[j];
    cj.j[j].forget = forget[j];
    cj.j[j].g64 = g64[j];
    cj.j[j].out = out[j];
    cj.j[j].half = 0;
  }
  kf::CtlPrefill(stream, cj, I(t), eps);
  return true;
}

bool CtlPrefillBf16(const float* x, std::uint32_t x_step, std::uint32_t ldx,
                    const float* msg, std::uint32_t ldm, const float* minv,
                    const float* xinv, const void* const* down,
                    const void* const* gain, const void* const* forget,
                    float* const* g64, float* const* out, std::uint32_t jobs,
                    std::uint32_t t, float eps, hipStream_t stream) {
  kf::CtlPJobs cj{};
  if (!MakeCtlP(x, x_step, ldx, msg, ldm, minv, xinv, jobs, t, &cj))
    return false;
  for (std::uint32_t j = 0; j < jobs; ++j) {
    cj.j[j].down = down[j];
    cj.j[j].gain = gain[j];
    cj.j[j].forget = forget[j];
    cj.j[j].g64 = g64[j];
    cj.j[j].out = out[j];
    cj.j[j].half = 1;
  }
  kf::CtlPrefill(stream, cj, I(t), eps);
  return true;
}

namespace {
/// The fused jobs' weights and outputs (k_ctl_fused reads down, gain,
/// forget, nw and writes nout16 and, when given, nout).
bool FusedCtl(kf::CtlPJobs& cj, std::uint32_t jobs, const void* const* down,
              const void* const* gain, const void* const* forget,
              const float* const* nw, void* const* half, float* out0,
              float* out1, float* out2, bool in16) {
  float* const out[3] = {out0, out1, out2};
  for (std::uint32_t j = jobs; j < 3; ++j)
    if (out[j] != nullptr)
      return false;
  for (std::uint32_t j = 0; j < jobs; ++j) {
    kf::CtlPJob& c = cj.j[j];
    c.down = down[j];
    c.gain = gain[j];
    c.forget = forget[j];
    c.half = 1;
    c.nw = nw[j];
    c.nout = out[j];
    c.nout16 = half[j];
    c.in16 = in16 ? 1 : 0;
  }
  return true;
}
}  // namespace

bool CtlPrefillNorm(const float* x, std::uint32_t x_step, std::uint32_t ldx,
                    const float* msg, std::uint32_t ldm, const float* minv,
                    const float* xinv, const void* const* down,
                    const void* const* gain, const void* const* forget,
                    const float* const* nw, void* const* half,
                    std::uint32_t jobs, float* out0, float* out1, float* out2,
                    std::uint32_t t, float eps, hipStream_t stream) {
  kf::CtlPJobs cj{};
  if (!MakeCtlP(x, x_step, ldx, msg, ldm, minv, xinv, jobs, t, &cj) ||
      !FusedCtl(cj, jobs, down, gain, forget, nw, half, out0, out1, out2,
                false))
    return false;
  kf::CtlPrefill(stream, cj, I(t), eps);
  return true;
}

bool CtlPrefillNorm16(const void* x, std::uint32_t x_step, std::uint32_t ldx,
                      const void* msg, std::uint32_t ldm, const float* minv,
                      const float* xinv, const void* const* down,
                      const void* const* gain, const void* const* forget,
                      const float* const* nw, void* const* half,
                      std::uint32_t jobs, float* out0, float* out1,
                      float* out2, std::uint32_t t, float eps,
                      hipStream_t stream) {
  kf::CtlPJobs cj{};
  if (!MakeCtlPShape(x_step, ldx, ldm, minv, xinv, jobs, t, &cj) ||
      !FusedCtl(cj, jobs, down, gain, forget, nw, half, out0, out1, out2,
                true))
    return false;
  // MakeCtlP's pointers in F16 elements (Gufo's H16At): job j reads x +
  // j * x_step and msg + j * 2304.
  const auto* xh = static_cast<const _Float16*>(x);
  const auto* mh = static_cast<const _Float16*>(msg);
  for (std::uint32_t j = 0; j < jobs; ++j) {
    cj.j[j].x = reinterpret_cast<const float*>(
        xh + static_cast<std::size_t>(j) * x_step);
    cj.j[j].msg = reinterpret_cast<const float*>(
        mh + static_cast<std::size_t>(j) * kEmbd);
  }
  kf::CtlPrefill(stream, cj, I(t), eps);
  return true;
}

bool RouterPrefill(const float* w, const float* x, float* logits,
                   std::uint32_t t, hipStream_t stream) {
  if (t == 0 || !Fit({t}))
    return false;
  kf::RouterPrefill(stream, w, x, logits, I(t), false);
  return true;
}

bool RouterPrefillBf16(const void* w, const float* x, float* logits,
                       std::uint32_t t, hipStream_t stream) {
  if (t == 0 || !Fit({t}))
    return false;
  kf::RouterPrefill(stream, w, x, logits, I(t), true);
  return true;
}

void Skinny16Prefill(const void* h16, const float* w, int rows, float* out,
                     int ldo, int t, hipStream_t stream) {
  kf::Skinny16Prefill(stream, h16, w, 0, rows, out, ldo, t);
}

}  // namespace gufo::models::inkling2::flat
