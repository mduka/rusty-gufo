// Flat launchers for the Inkling 2 Mini kernels (src/models/inkling2/hip):
// the struct arguments of fast.hpp and kernels.hpp built from flat pointers
// and scalars that launch.toml can describe. Each adapter refuses (returns
// false, launching nothing) a geometry the kernels do not handle.
//
// Session state. The decode kernels find a row's KV cache and convolution
// history through a device table of fast::SlotEntry (row r at entry r * 48),
// as Gufo's d_tbl: `slots` points at the visit's entry of the launch's first
// row in a gufo_hip::SlotBatch, `slot_rows` at that row's index among its
// session's rows; CommitVerifyConv takes the session's own table (Gufo's
// tbl_). The generated launchers check both against the table's extents.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/hip/kernels.hpp"

namespace gufo::models::inkling2::flat {

/// Most rows of one decode or verification step (Engine::kMaxB).
inline constexpr std::uint32_t kMaxRows = 64;
/// Visits of a token: entries of one session's slot table.
inline constexpr std::uint32_t kVisits = 48;

// --- kernels.hpp -------------------------------------------------------------

/// hip::Mix of `n` states, reading the F16 copy states16[i] instead of
/// states[i] where given (dim 2304). The rows go to `out`, or as F16 to
/// `out16` (dim 2304; the inverse RMS is then summed from the F16 values):
/// exactly one of the two is given.
bool MixStates(const float* const* states, const void* const* states16,
               std::uint32_t n, const float* query, std::uint32_t nq,
               std::uint32_t dim, std::uint32_t t_count, float* out, float eps,
               float* inv_out, void* out16, hipStream_t stream);

/// hip::Softcap of `n` values.
bool Softcap(float* x, std::size_t n, float cap, hipStream_t stream);

// --- fast.hpp: projections
// ----------------------------------------------------

/// fast::ProjMulti of the five attention projections (q 3072, gate 3072,
/// rel 384, k 1024, v 1024 rows of 2304 Q8_0 values) into y rows of 8576:
/// q, gate and rel read input 0, k and v inputs 1 and 2 when `inputs` is 3.
bool AttnProj(const void* wq, const void* wgate, const void* wrel,
              const void* wk, const void* wv, const float* x,
              std::uint32_t inputs, std::uint32_t ldx, float* y,
              std::uint32_t ldy, std::uint32_t nb, hipStream_t stream);
/// AttnProj with the sink projection (24 rows) in the same launch.
bool AttnProjWindow(const void* wq, const void* wgate, const void* wrel,
                    const void* wk, const void* wv, const void* wsink,
                    int sink_type, const float* x, std::uint32_t inputs,
                    std::uint32_t ldx, float* y, std::uint32_t ldy, float* sink,
                    std::uint32_t sink_stride, std::uint32_t nb,
                    hipStream_t stream);
/// AttnProj with the sink and the K/V dynamic-tap projections (32 rows each,
/// into dyn[b][0..32) and dyn[b][32..64)).
bool AttnProjGlobal(const void* wq, const void* wgate, const void* wrel,
                    const void* wk, const void* wv, const void* wsink,
                    int sink_type, const void* wkconv, int kconv_type,
                    const void* wvconv, int vconv_type, const float* x,
                    std::uint32_t inputs, std::uint32_t ldx, float* y,
                    std::uint32_t ldy, float* sink, std::uint32_t sink_stride,
                    float* dyn, std::uint32_t dyn_stride, std::uint32_t nb,
                    hipStream_t stream);
/// fast::ProjMma of the same projections from QuantRows(2304, x, inputs).
bool AttnProjMma(const void* wq, const void* wgate, const void* wrel,
                 const void* wk, const void* wv, const void* qa,
                 const float* qs, std::uint32_t inputs, float* y,
                 std::uint32_t ldy, std::uint32_t nb, hipStream_t stream);
bool AttnProjMmaWindow(const void* wq, const void* wgate, const void* wrel,
                       const void* wk, const void* wv, const void* wsink,
                       int sink_type, const void* qa, const float* qs,
                       const float* x, std::uint32_t inputs, std::uint32_t ldx,
                       float* y, std::uint32_t ldy, float* sink,
                       std::uint32_t sink_stride, std::uint32_t nb,
                       hipStream_t stream);
bool AttnProjMmaGlobal(const void* wq, const void* wgate, const void* wrel,
                       const void* wk, const void* wv, const void* wsink,
                       int sink_type, const void* wkconv, int kconv_type,
                       const void* wvconv, int vconv_type, const void* qa,
                       const float* qs, const float* x, std::uint32_t inputs,
                       std::uint32_t ldx, float* y, std::uint32_t ldy,
                       float* sink, std::uint32_t sink_stride, float* dyn,
                       std::uint32_t dyn_stride, std::uint32_t nb,
                       hipStream_t stream);

bool GemvQ8(std::uint32_t k, const void* w, const float* x, float* y,
            std::uint32_t m, float softcap, std::uint32_t nb,
            hipStream_t stream);
bool QuantRows(std::uint32_t k, const float* x, std::uint32_t per,
               std::uint32_t ldt, std::uint32_t nb, void* qa, float* qs,
               hipStream_t stream);
bool GemvMma(std::uint32_t k, const void* w, const void* qa, const float* qs,
             float* y, std::uint32_t m, float softcap, std::uint32_t nb,
             hipStream_t stream);

/// Small projections without the Q8 projection launch (fast::Tiny): the sink
/// (input 0), and for TinyGlobal the K/V dynamic taps (inputs 1 and 2 when
/// `inputs` is 3).
bool TinyWindow(const void* wsink, int sink_type, const float* x,
                std::uint32_t inputs, std::uint32_t ldx, float* sink,
                std::uint32_t sink_stride, std::uint32_t nb,
                hipStream_t stream);
bool TinyGlobal(const void* wsink, int sink_type, const void* wkconv,
                int kconv_type, const void* wvconv, int vconv_type,
                const float* x, std::uint32_t inputs, std::uint32_t ldx,
                float* sink, std::uint32_t sink_stride, float* dyn,
                std::uint32_t dyn_stride, std::uint32_t nb, hipStream_t stream);

// --- fast.hpp: router and experts (128 experts, 8 per token) -----------------

/// fast::Router; zeroes `counter` first, so every token's last block writes
/// its IDs.
bool Router(const float* w, const float* bias, const float* x, float* logit_ws,
            std::uint32_t* counter, std::int32_t* ids, float* wts, float rscale,
            std::uint32_t nb, hipStream_t stream);
bool RouterBf16(const void* w, const float* bias, const float* x,
                float* logit_ws, std::uint32_t* counter, std::int32_t* ids,
                float* wts, float rscale, std::uint32_t nb, hipStream_t stream);
bool MoeGu(const void* w, int type, const float* escale, const float* x,
           const std::int32_t* ids, float* a, float beta, float lb,
           std::uint32_t nb, hipStream_t stream);
bool MoeDownE(const void* w, int type, const float* escale, const float* a,
              const std::int32_t* ids, const float* wts, float* yp,
              std::uint32_t nb, hipStream_t stream);
bool MoeGuDown(const void* wgu, int gu_type, const float* gscale,
               const void* wd, int d_type, const float* dscale, const float* x,
               const std::int32_t* ids, const float* wts, float* a, float* yp,
               std::uint32_t* cnt, float beta, float lb, std::uint32_t nb,
               hipStream_t stream);

/// Words of the expert-group table: sorted pairs, then used experts, their
/// first pairs and pair counts (128 each) and the used-expert count.
inline constexpr std::uint32_t kGroupTail = 3 * 128 + 1;
/// fast::MoeRouteGroup into `groups` (entries past the used experts keep
/// earlier values, which the grouped kernels never read).
bool MoeRouteGroup(const std::int32_t* ids, std::int32_t* groups,
                   std::uint32_t pairs, hipStream_t stream);
bool MoeQuantGrouped(bool nvfp4, const float* x, std::uint32_t nv,
                     std::uint32_t k, void* qx, hipStream_t stream);
bool MoeGuGrouped(const void* w, int type, const float* escale,
                  const std::int32_t* ids, const std::int32_t* groups,
                  const void* qx, float* a, std::uint32_t pairs,
                  std::uint32_t slots, float beta, float lb,
                  hipStream_t stream);
bool MoeDownGrouped(const void* w, int type, const float* escale,
                    const std::int32_t* ids, const std::int32_t* groups,
                    const void* qx, const float* wts, float* yp,
                    std::uint32_t pairs, std::uint32_t slots,
                    hipStream_t stream);

/// fast::TouchN over `count` (at most 16) ranges.
bool Touch(const void* const* ranges, const std::size_t* bytes,
           std::uint32_t count, std::uint32_t blocks, hipStream_t stream);

// --- fast.hpp: mixes, norms, loop controllers --------------------------------

/// fast::Mix of a prefill ubatch, reading the F16 copy states16[i] instead of
/// states[i] where given: query q's rows go to out_q and its F16 copy to
/// half_q, each when given (one of them at least), normalised with nw_q when
/// given (q < nq <= 3).
bool MixRows(const float* const* states, const void* const* states16,
             std::uint32_t n, const float* query, std::uint32_t nq, float* out0,
             float* out1, float* out2, void* half0, void* half1, void* half2,
             const float* nw0, const float* nw1, const float* nw2,
             std::uint32_t ntok, float eps, hipStream_t stream);
/// fast::Mix of a decode step into out[t * ostride + q * 2304 + c]; nw_q
/// normalises query q < 3 when given.
bool MixOut(const float* const* states, std::uint32_t n, const float* query,
            std::uint32_t nq, float* out, std::uint32_t ostride,
            const float* nw0, const float* nw1, const float* nw2,
            std::uint32_t ntok, float eps, hipStream_t stream);
/// fast::Mix (one query) with the previous operation's post-convolution and
/// residual (ConvResid) first: the states are st0..st5 (the given prefix),
/// then `blk` when given, then `cur`. With `capture` (verification),
/// `slot_rows` holds each row's index among its session's rows. With
/// `steer_v` the operation's input is steered (ConvResidArgs::steer_v): by
/// the pre-pass scales `steer_scale` (ConvResidSteerScales; a verification
/// needs them), else by each row's own.
bool MixConvResid(const float* st0, const float* st1, const float* st2,
                  const float* st3, const float* st4, const float* st5,
                  const float* query, float* out, std::uint32_t ostride,
                  const float* nw, const float* x, std::uint32_t parts,
                  const float* w, std::uint32_t conv_off, float scale,
                  float* cur, float* blk, float* capture,
                  const fast::SlotEntry* slots, const std::int32_t* slot_rows,
                  std::uint32_t ntok, float eps, const float* steer_v,
                  const float* steer_scale, float steer_coefficient,
                  bool steer_ablate, hipStream_t stream);
/// fast::ConvResid (`capture`, `slot_rows` and the steering as for
/// MixConvResid).
bool ConvResid(const float* x, std::uint32_t parts, const float* w,
               std::uint32_t conv_off, float scale, float* cur, float* blk,
               float* capture, const fast::SlotEntry* slots,
               const std::int32_t* slot_rows, std::uint32_t rows,
               const float* steer_v, const float* steer_scale,
               float steer_coefficient, bool steer_ablate, hipStream_t stream);
/// fast::ConvResidSteerScales: the steering scales of `rows` rows of x
/// (summed over `parts`, 1 or 8, rows per row) into `scales`.
bool ConvResidSteerScales(const float* x, std::uint32_t parts,
                          const float* steer_v, float steer_coefficient,
                          bool steer_ablate, float* scales, std::uint32_t rows,
                          hipStream_t stream);
/// fast::CommitVerifyConv over the 48 histories of one session's table.
bool CommitVerifyConv(const fast::SlotEntry* table, const float* capture,
                      std::uint32_t keep, std::uint32_t row0,
                      hipStream_t stream);

/// fast::Rms: job j normalises x (shared by every job) with w[j] into
/// out[t * ostride + j * 2304].
bool RmsJobs(const float* x, std::uint32_t xstride, const float* const* w,
             std::uint32_t jobs, float* out, std::uint32_t ostride,
             std::uint32_t nb, float eps, hipStream_t stream);

/// fast::CtlGate: job j reads x + j * x_step and msg + j * 2304 (token
/// strides xstride and mstride) and writes g64 + j * 64 (stride gstride).
bool CtlGate(const float* x, std::uint32_t x_step, std::uint32_t xstride,
             const float* msg, std::uint32_t mstride, const float* const* down,
             std::uint32_t jobs, float* g64, std::uint32_t gstride,
             std::uint32_t nb, float eps, hipStream_t stream);
bool CtlGateBf16(const float* x, std::uint32_t x_step, std::uint32_t xstride,
                 const float* msg, std::uint32_t mstride,
                 const void* const* down, std::uint32_t jobs, float* g64,
                 std::uint32_t gstride, std::uint32_t nb, float eps,
                 hipStream_t stream);
/// fast::CtlApplyRms: job j writes ctl + j * 2304 (stride cstride) and its
/// norm with nw[j] into norm + j * 2304 (stride nstride).
bool CtlApplyRms(const float* x, std::uint32_t x_step, std::uint32_t xstride,
                 const float* msg, std::uint32_t mstride, const float* g64,
                 std::uint32_t gstride, const float* const* gain,
                 const float* const* forget, const float* const* nw,
                 std::uint32_t jobs, float* ctl, std::uint32_t cstride,
                 float* norm, std::uint32_t nstride, std::uint32_t* cnt,
                 std::uint32_t nb, float eps, hipStream_t stream);
/// The same with BF16 gain/forget in CtlWeightsK4's layout.
bool CtlApplyRmsBf16(const float* x, std::uint32_t x_step,
                     std::uint32_t xstride, const float* msg,
                     std::uint32_t mstride, const float* g64,
                     std::uint32_t gstride, const void* const* gain,
                     const void* const* forget, const float* const* nw,
                     std::uint32_t jobs, float* ctl, std::uint32_t cstride,
                     float* norm, std::uint32_t nstride, std::uint32_t* cnt,
                     std::uint32_t nb, float eps, hipStream_t stream);

// --- fast.hpp: decode attention
// ------------------------------------------------

/// fast::KvPrep (verification): K at kv, V at kv + 1024 (token stride ld),
/// dynamic taps at dyn and dyn + 32 (stride ldd) when given; `slot_rows`
/// holds each row's index among its session's rows.
bool KvPrep(const float* kv, std::uint32_t ld, const float* dyn,
            std::uint32_t ldd, const float* wk, const float* wv,
            const std::int32_t* pos, float scale, float qk_thr, float eps,
            float* capture, const fast::SlotEntry* slots,
            const std::int32_t* slot_rows, std::uint32_t rows,
            hipStream_t stream);

/// The decode attention: q at proj, gate at proj + 3072, rel at proj + 6144
/// (token stride ldp). AttnDecodeRows takes rows of one session (global
/// visits), AttnDecodeSegs rows of several sessions (global visits).
bool AttnDecode(const float* proj, std::uint32_t ldp, const float* qscale,
                const float* rclip, const void* bt, const float* sink,
                const std::int32_t* pos, float* out, float* ws_o, float* ws_m,
                float* ws_l, std::uint32_t ws_tok, bool swa,
                std::uint32_t chunk, std::uint32_t nsplit, float qk_thr,
                float r_thr, float tau_floor, float tau_alpha,
                const fast::SlotEntry* slots, std::uint32_t rows,
                hipStream_t stream);
bool AttnDecodeRows(const float* proj, std::uint32_t ldp, const float* qscale,
                    const float* rclip, const void* bt, const float* sink,
                    const std::int32_t* pos, float* out, float* ws_o,
                    float* ws_m, float* ws_l, std::uint32_t ws_tok,
                    std::uint32_t nsplit, float qk_thr, float r_thr,
                    float tau_floor, float tau_alpha,
                    const fast::SlotEntry* slots, std::uint32_t rows,
                    hipStream_t stream);
bool AttnDecodeSegs(const float* proj, std::uint32_t ldp, const float* qscale,
                    const float* rclip, const void* bt, const float* sink,
                    const std::int32_t* pos, float* out, float* ws_o,
                    float* ws_m, float* ws_l, std::uint32_t ws_tok,
                    std::uint32_t nsplit, float qk_thr, float r_thr,
                    float tau_floor, float tau_alpha,
                    const fast::SlotEntry* slots, const std::int32_t* slot_rows,
                    std::uint32_t rows, hipStream_t stream);
/// fast::KvAttnDecode of one row per session: K at proj + 6528, V at
/// proj + 7552, dynamic taps at dyn and dyn + 32 when given.
bool KvAttnDecode(const float* proj, std::uint32_t ldp, const float* dyn,
                  std::uint32_t ldd, const float* wk, const float* wv,
                  float scale, float eps, const float* qscale,
                  const float* rclip, const void* bt, const float* sink,
                  const std::int32_t* pos, float* out, float* ws_o, float* ws_m,
                  float* ws_l, std::uint32_t ws_tok, bool swa,
                  std::uint32_t chunk, std::uint32_t nsplit, float qk_thr,
                  float r_thr, float tau_floor, float tau_alpha,
                  const fast::SlotEntry* slots, std::uint32_t rows,
                  hipStream_t stream);

bool RowsLinearSample(const float* logits, std::uint32_t rows,
                      std::uint32_t vocab, const float* temp,
                      const float* min_p, const std::uint64_t* u,
                      std::uint64_t* ws, std::int32_t* out, hipStream_t stream);

// --- fast.hpp: prefill
// ---------------------------------------------------------

/// fast::GemmDense over `tokens` rows of F16 activations and the work items
/// GemmDenseItems wrote for them.
bool GemmDense(const void* w, std::uint32_t m, std::uint32_t k, const void* ah,
               float* out, const std::int32_t* items, std::uint32_t tokens,
               std::uint32_t tile, hipStream_t stream);
/// fast::GemmDenseMulti of five jobs (the attention projections' q, gate, k,
/// v and rel, in the engine's order): job j's out_j [tokens][m_j] = W_j
/// (Q8_0, K 2304) x ah_j, 256-token items only.
bool GemmDenseMulti(const void* w0, std::uint32_t m0, const void* ah0,
                    float* out0, const void* w1, std::uint32_t m1,
                    const void* ah1, float* out1, const void* w2,
                    std::uint32_t m2, const void* ah2, float* out2,
                    const void* w3, std::uint32_t m3, const void* ah3,
                    float* out3, const void* w4, std::uint32_t m4,
                    const void* ah4, float* out4, const std::int32_t* items,
                    std::uint32_t tokens, std::uint32_t tile,
                    hipStream_t stream);
/// fast::DenseItemsOf: the work items of GemmDense over `tokens` rows in
/// `tile`-row items (64, 128 or 256, at most 1024 items). DenseItemsOf
/// takes 64 and 128; the 256-token items come from the same arithmetic in
/// the adapter's own kernel (Gufo uploads them from the host).
void GemmDenseItems(std::int32_t* items, std::uint32_t tokens,
                    std::uint32_t tile, hipStream_t stream);

/// Words of fast::MoeWs's index arrays for `p` pairs in `tile`-pair items:
/// cnt 128, goff 129, fill 128, nitems 1, item_e/start/n `p / tile + 128`
/// each, postok and pair `p` each.
std::size_t MoeRouteWords(std::uint32_t p, std::uint32_t tile);
/// fast::MoeRoute into `route` (index arrays) and `posw`.
bool MoeRoute(const std::int32_t* ids, const float* wts, std::int32_t* route,
              float* posw, std::uint32_t p, std::uint32_t tile,
              hipStream_t stream);
bool MoeGuPrefill(const void* w, int type, const float* escale, const void* ah,
                  void* act16, const std::int32_t* ids,
                  const std::int32_t* route, std::uint32_t p,
                  std::uint32_t tile, float beta, float lb, hipStream_t stream);
/// The (token, slot) rows go to `pairs` as F16 [p][2304], without the
/// routing weight (MoeTail applies it).
bool MoeDownPrefill(const void* w, int type, const float* escale,
                    const void* act16, void* pairs, const std::int32_t* ids,
                    const std::int32_t* route, const float* posw,
                    std::uint32_t p, std::uint32_t tile, hipStream_t stream);
/// fast::MoeTail and fast::MoeTailStateCapture over the F16 slot rows
/// MoeDownPrefill wrote, weighted by `sw` [t][8]; with `sv`, token t's slot
/// sum steered by direction sv and scale ss[t].
void MoeTail(const void* pairs, float* state, const float* w, float* cur, int t,
             int c, float scale, const float* sw, const float* sv,
             const float* ss, hipStream_t stream);
void MoeTailStateCapture(const void* pairs, const float* old_state,
                         float* dst_state, int t, int c, const float* sw,
                         const float* sv, const float* ss, hipStream_t stream);

/// fast::AttnPrefill with the K/V short convolutions in the cache write: the
/// histories are conv[0 .. 3072) (K) and conv[3072 .. 6144) (V). Queries from
/// row `qfrom` on (PrefillAttn::qfrom): every K/V row is written; qn, rn,
/// out and out16 hold rows [qfrom, n) from their start.
bool AttnPrefill(std::uint32_t n, std::uint32_t pos0, std::uint32_t cap,
                 bool swa, const float* kraw, const float* vraw,
                 const float* conv, const float* kw, const float* vw,
                 const float* kdyn, const float* vdyn, float conv_scale,
                 const float* q, const float* r, const float* qscale,
                 const float* rclip, void* kc, void* vc, void* qn, float* rn,
                 const void* bt, const float* sink, const float* gate,
                 float* out, void* out16, float qk_thr, float r_thr, float eps,
                 float tau_floor, float tau_alpha, std::uint32_t qfrom,
                 hipStream_t stream);

/// fast::CtlPrefill: job j reads x + j * x_step (token stride ldx), msg +
/// j * 2304 (stride ldm), minv + j * t and xinv + (x_step ? j * t : 0) when
/// given, and writes g64[j] and out[j] ([t][2304]).
bool CtlPrefill(const float* x, std::uint32_t x_step, std::uint32_t ldx,
                const float* msg, std::uint32_t ldm, const float* minv,
                const float* xinv, const float* const* down,
                const float* const* gain, const float* const* forget,
                float* const* g64, float* const* out, std::uint32_t jobs,
                std::uint32_t t, float eps, hipStream_t stream);
bool CtlPrefillBf16(const float* x, std::uint32_t x_step, std::uint32_t ldx,
                    const float* msg, std::uint32_t ldm, const float* minv,
                    const float* xinv, const void* const* down,
                    const void* const* gain, const void* const* forget,
                    float* const* g64, float* const* out, std::uint32_t jobs,
                    std::uint32_t t, float eps, hipStream_t stream);
/// CtlPrefill with the input norms (k_ctl_fused: BF16 down, gain and forget):
/// job j writes its normalised rows to half[j] (F16) and, when given, to
/// out_j (F32). CtlPrefillNorm16 reads x and msg as F16 rows (CtlPJob::in16;
/// steps and strides in elements).
bool CtlPrefillNorm(const float* x, std::uint32_t x_step, std::uint32_t ldx,
                    const float* msg, std::uint32_t ldm, const float* minv,
                    const float* xinv, const void* const* down,
                    const void* const* gain, const void* const* forget,
                    const float* const* nw, void* const* half,
                    std::uint32_t jobs, float* out0, float* out1, float* out2,
                    std::uint32_t t, float eps, hipStream_t stream);
bool CtlPrefillNorm16(const void* x, std::uint32_t x_step, std::uint32_t ldx,
                      const void* msg, std::uint32_t ldm, const float* minv,
                      const float* xinv, const void* const* down,
                      const void* const* gain, const void* const* forget,
                      const float* const* nw, void* const* half,
                      std::uint32_t jobs, float* out0, float* out1, float* out2,
                      std::uint32_t t, float eps, hipStream_t stream);

bool RouterPrefill(const float* w, const float* x, float* logits,
                   std::uint32_t t, hipStream_t stream);
bool RouterPrefillBf16(const void* w, const float* x, float* logits,
                       std::uint32_t t, hipStream_t stream);
/// fast::Skinny16Prefill of the F32 (BF16-valued) weights: out[t * ldo + r]
/// = W[r] . h16[t] for r < rows (1 to 32; the kernel reads rows 0 .. 32).
void Skinny16Prefill(const void* h16, const float* w, int rows, float* out,
                     int ldo, int t, hipStream_t stream);

// --- vision/vision_encoder.hip (adapters_vision.hip)
// --------------------------
//
// The vision encoder's kernels with EncodeFast's grids: rows of 1024 values
// (16 heads of 64), FFN 4096, patches of 20 x 20 x 3, 2 x 2 merged tokens of
// 4096. Binary16 operands (`void*`) are 16-byte aligned with row strides of
// whole 8-value chunks; the GEMMs take N in 128-column tiles and K in steps
// of 32 (FastGemm), and refuse anything else.

/// k_patchify: the RGB8 image (height x width) as grid_h x grid_w patches of
/// 1200 values (channel, row, column), -1 past the image, minus mean255 and
/// over std255 per channel.
bool VisionPatchify(const std::uint8_t* image, std::uint32_t width,
                    std::uint32_t height, std::uint32_t grid_w,
                    std::uint32_t grid_h, const float* mean255,
                    const float* std255, float* patches, hipStream_t stream);
/// k_gemm_ref<F32, store> (the patch embedding): c[i * ldc + j] =
/// a[i * lda ..] . w[j * ldw ..] over k, i < m, j < n, FP32.
bool VisionGemmF32(const float* a, std::uint32_t lda, const float* w,
                   std::uint32_t ldw, std::uint32_t m, std::uint32_t n,
                   std::uint32_t k, float* c, std::uint32_t ldc,
                   hipStream_t stream);
/// k_embed: x row 0 = cls + cls_pos, row 1 + p = patch row p + the 32 x 32
/// position table resized bilinearly to grid_h x grid_w.
bool VisionEmbed(const float* patch_rows, const float* cls,
                 const float* cls_pos, const float* pos, std::uint32_t grid_w,
                 std::uint32_t grid_h, float* x, hipStream_t stream);
/// k_layernorm<float> of `rows` rows of 1024 in place.
bool VisionLayerNormInPlace(float* x, const float* w, const float* b,
                            std::uint32_t rows, float eps, hipStream_t stream);
/// k_layernorm<_Float16>: rows of 1024 to binary16 rows of stride ldy.
bool VisionLayerNormHalf(const float* x, const float* w, const float* b,
                         void* y, std::uint32_t ldy, std::uint32_t rows,
                         float eps, hipStream_t stream);
/// k_rope_table: (cos, sin) pairs [positions][16] of the 2-D RoPE.
bool VisionRopeTable(float* rope, std::uint32_t positions, float theta,
                     hipStream_t stream);
/// FastGemm<kFQkv> of the fused Wq | Wk | Wv (3072 rows): q and key binary16
/// rows of 1024 (RoPE, q scaled by qscale), vt binary16 [1024][ldvt].
bool VisionGemmQkv(const void* a, std::uint32_t lda, const void* w,
                   std::uint32_t ldw, std::uint32_t m, std::uint32_t k,
                   const float* bias, void* q, void* key, void* vt,
                   std::uint32_t ldvt, std::uint32_t grid_w, float qscale,
                   const float* rope, hipStream_t stream);
/// k_attn_h: attention of n tokens over q, k and vt, binary16 rows of stride
/// ldo.
bool VisionAttention(const void* q, const void* k, const void* vt,
                     std::uint32_t ldvt, void* out, std::uint32_t ldo,
                     std::uint32_t n, hipStream_t stream);
/// FastGemm<kFResScale>: c[i * ldc + j] += ls[j] * (a . w + bias).
bool VisionGemmResScale(const void* a, std::uint32_t lda, const void* w,
                        std::uint32_t ldw, std::uint32_t m, std::uint32_t n,
                        std::uint32_t k, const float* bias, const float* ls,
                        float* c, std::uint32_t ldc, hipStream_t stream);
/// FastGemm<kFGeluH>: h[i * ldh + j] = f16(gelu(a . w + bias)).
bool VisionGemmGeluHalf(const void* a, std::uint32_t lda, const void* w,
                        std::uint32_t ldw, std::uint32_t m, std::uint32_t n,
                        std::uint32_t k, const float* bias, void* h,
                        std::uint32_t ldh, hipStream_t stream);
/// FastGemm<kFStore>: c[i * ldc + j] = a . w + bias.
bool VisionGemmStore(const void* a, std::uint32_t lda, const void* w,
                     std::uint32_t ldw, std::uint32_t m, std::uint32_t n,
                     std::uint32_t k, const float* bias, float* c,
                     std::uint32_t ldc, hipStream_t stream);
/// k_merge_h: patch rows 1.. of x as 2 x 2 merged binary16 tokens of 4096
/// (tok_h x tok_w, stride ldm).
bool VisionMergeHalf(const float* x, std::uint32_t grid_w, std::uint32_t tok_w,
                     std::uint32_t tok_h, void* out, std::uint32_t ldm,
                     hipStream_t stream);

}  // namespace gufo::models::inkling2::flat
