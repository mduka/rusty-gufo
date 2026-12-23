#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <utility>

#include "src/families/qwen/qwen4exp_engine/kernels/adapters.hpp"
#include "src/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h"
#include "src/families/qwen/qwen4exp_engine/mtp_sampling.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

constexpr std::uint32_t kRollbackCapacity =
    static_cast<std::uint32_t>(std::size(RollbackRows{}.rows));

/// The steering term of a combine's block output write: a null direction
/// leaves the row unsteered.
::gufo::hip::SteeringTerm Steer(const float* v, float coefficient,
                                bool ablate) {
  return {v, coefficient, ablate};
}

/// The tier takes `int` shapes.
bool FitsInt(std::uint32_t value) {
  return value <= static_cast<std::uint32_t>(INT_MAX);
}

/// Initialises the tier once per process (thread-safe static): the device
/// context and its pool, which calls from several threads then share.
bool MmqReady() {
  static const bool ready =
      qwen4exp_mmq_init(0) == 0 && qwen4exp_mmq_set_scratch(nullptr, 0) == 0;
  return ready;
}

/// Whether the tier's Q8_1 rows of width k carry no padding, so a
/// producer's contiguous element order is the layout (the C++ executor's
/// UnpaddedQ8).
bool UnpaddedQ8(std::uint32_t k) {
  return k % 32 == 0 && FitsInt(k) &&
         qwen4exp_mmq_q8_1_bytes(1, static_cast<int>(k)) == k / 32 * 36;
}

/// A routed projection's shape in the tier's `int`s.
struct Shape {
  bool valid;
  int m, k, tokens, experts, used;
  Shape(std::uint32_t m, std::uint32_t k, std::uint32_t tokens,
        std::uint32_t experts, std::uint32_t used)
      : valid(FitsInt(m) && FitsInt(k) && FitsInt(tokens) && FitsInt(experts) &&
              FitsInt(used)),
        m(static_cast<int>(m)),
        k(static_cast<int>(k)),
        tokens(static_cast<int>(tokens)),
        experts(static_cast<int>(experts)),
        used(static_cast<int>(used)) {}
};

/// Serves this thread's tier allocations from the caller's scratch for one
/// call.
class Scratch {
public:
  Scratch(void* base, std::size_t bytes)
      : valid(MmqReady() && base != nullptr &&
              reinterpret_cast<std::uintptr_t>(base) % 256 == 0 &&
              qwen4exp_mmq_set_scratch(base, bytes) == 0) {}
  ~Scratch() {
    if (valid) {
      (void)qwen4exp_mmq_set_scratch(nullptr, 0);
    }
  }
  Scratch(const Scratch&) = delete;
  Scratch& operator=(const Scratch&) = delete;

  const bool valid;
};

/// The in-pass checkpoint prefixes of a pass of `n_tokens` rows: the first
/// `count` (at most kMaxPassCheckpoints) ascend from 1 to n_tokens, the rest
/// are zero.
bool CheckpointRows(const std::uint32_t (&tokens)[kMaxPassCheckpoints],
                    std::uint32_t count, std::uint32_t n_tokens,
                    PassCheckpoints* rows) {
  if (count > kMaxPassCheckpoints) {
    return false;
  }
  for (std::uint32_t i = 0; i < kMaxPassCheckpoints; ++i) {
    if (i < count ? tokens[i] == 0 || tokens[i] > n_tokens ||
                        (i != 0 && tokens[i] <= tokens[i - 1])
                  : tokens[i] != 0) {
      return false;
    }
    rows->tokens[i] = tokens[i];
  }
  rows->count = count;
  return true;
}

}  // namespace

void NarrowToHalf(const float* x, __half* out, std::size_t count,
                  hipStream_t stream) {
  NarrowActivations(x, out, false, count, stream);
}

bool SmallGemmC12Rows(const void* rows, const void* side,
                      std::size_t side_bytes, bool bf16, const float* x,
                      float* out, std::uint32_t n_tokens, std::uint32_t m,
                      std::uint32_t k, hipStream_t stream) {
  // An escaped block's 32 values are read as four 16-byte words.
  if (side_bytes < 32 * sizeof(std::uint16_t) || m == 0)
    return false;
  return SmallGemmC12(C12Weights{rows, side, bf16}, x, out, n_tokens, m, k,
                      stream);
}

bool PleConvRows(const float* in, const float* w, float* history,
                 float* history_scratch, float* out, float* const* snapshots,
                 std::uint32_t snapshot_count, std::uint32_t n_tokens,
                 std::uint32_t channels, std::uint32_t kernel,
                 std::uint32_t dilation, hipStream_t stream) {
  // Rows are written for every proper prefix: n_tokens - 1 of them.
  if (snapshot_count > kRollbackCapacity ||
      (snapshot_count != 0 && snapshot_count + 1 < n_tokens)) {
    return false;
  }
  RollbackRows rows;
  for (std::uint32_t i = 0; i < snapshot_count; ++i) {
    rows.rows[i] = snapshots[i];
  }
  PleConv(in, w, history, history_scratch, out, rows, n_tokens, channels,
          kernel, dilation, stream);
  return true;
}

bool GatedDeltaNetRows(
    const float* qkv, std::uint32_t qkv_stride, const float* z,
    std::uint32_t z_stride, const float* alpha_beta, const float* conv_w,
    const float* a, const float* dt, const float* norm_w, float* conv_state,
    float* conv_scratch, float* qn, float* kn, float* raw, float* state,
    float* out, void* out_q8, __half* out_half, void* out_rows,
    float* state_first, float* conv_first, float* const* state_rest,
    float* const* conv_rest, std::uint32_t rest, std::uint32_t n_tokens,
    std::uint32_t k_heads, std::uint32_t v_heads, std::uint32_t kernel,
    bool row_split, bool convolved, float eps, std::uint32_t out_half_stride,
    float* checkpoint_state_0, float* checkpoint_state_1,
    float* checkpoint_state_2, float* checkpoint_state_3,
    float* checkpoint_history_0, float* checkpoint_history_1,
    float* checkpoint_history_2, float* checkpoint_history_3,
    std::uint32_t checkpoint_tokens_0, std::uint32_t checkpoint_tokens_1,
    std::uint32_t checkpoint_tokens_2, std::uint32_t checkpoint_tokens_3,
    std::uint32_t checkpoints, hipEvent_t z_ready, hipStream_t stream) {
  const bool snapshots = state_first != nullptr;
  float* const states[] = {checkpoint_state_0, checkpoint_state_1,
                           checkpoint_state_2, checkpoint_state_3};
  float* const histories[] = {checkpoint_history_0, checkpoint_history_1,
                              checkpoint_history_2, checkpoint_history_3};
  const std::uint32_t tokens[] = {checkpoint_tokens_0, checkpoint_tokens_1,
                                  checkpoint_tokens_2, checkpoint_tokens_3};
  PassCheckpoints rows;
  if (!CheckpointRows(tokens, checkpoints, n_tokens, &rows) ||
      (checkpoints != 0 && snapshots)) {
    return false;
  }
  GdnCheckpoint capture;
  for (std::uint32_t i = 0; i < kMaxPassCheckpoints; ++i) {
    if ((i < checkpoints) != (states[i] != nullptr) ||
        (i < checkpoints) != (histories[i] != nullptr)) {
      return false;
    }
    capture.state[i] = states[i];
    capture.history[i] = histories[i];
    capture.tokens[i] = tokens[i];
  }
  capture.count = checkpoints;
  if (snapshots != (conv_first != nullptr) || (!snapshots && rest != 0) ||
      rest + 1 > kRollbackCapacity ||
      (snapshots && (convolved || rest + 2 < n_tokens))) {
    return false;
  }
  if (static_cast<int>(out != nullptr) + static_cast<int>(out_q8 != nullptr) +
          static_cast<int>(out_half != nullptr) !=
      1) {
    return false;
  }
  if (out_rows != nullptr && (out == nullptr || (v_heads * 128) % 512 != 0)) {
    return false;
  }
  if (out_half_stride != 0 &&
      (out_half == nullptr || out_half_stride < v_heads * 128)) {
    return false;
  }
  RollbackRows state_rows;
  RollbackRows conv_rows;
  if (snapshots) {
    state_rows.rows[0] = state_first;
    conv_rows.rows[0] = conv_first;
    for (std::uint32_t i = 0; i < rest; ++i) {
      state_rows.rows[i + 1] = state_rest[i];
      conv_rows.rows[i + 1] = conv_rest[i];
    }
  }
  // False when the wait for `z_ready` cannot be queued.
  return GatedDeltaNet(qkv, qkv_stride, z, z_stride, alpha_beta, conv_w, a, dt,
                       norm_w, conv_state, conv_scratch, qn, kn, raw, state,
                       out, out_q8, state_rows, conv_rows, n_tokens, k_heads,
                       v_heads, 128, kernel, row_split, convolved, eps, stream,
                       out_half, capture, out_half_stride, out_rows, z_ready);
}

bool DenseF16SsmGemmRows(
    const void* w, const __half* x, const float* conv_w, const float* history,
    float* qkvz, float* convolved, std::uint32_t n_tokens, std::uint32_t m,
    std::uint32_t k, std::uint32_t channels, std::uint32_t kernel,
    std::uint32_t checkpoint_tokens_0, std::uint32_t checkpoint_tokens_1,
    std::uint32_t checkpoint_tokens_2, std::uint32_t checkpoint_tokens_3,
    std::uint32_t checkpoints, hipStream_t z_stream, hipEvent_t z_start,
    hipStream_t stream) {
  const std::uint32_t tokens[] = {checkpoint_tokens_0, checkpoint_tokens_1,
                                  checkpoint_tokens_2, checkpoint_tokens_3};
  PassCheckpoints rows;
  if (!CheckpointRows(tokens, checkpoints, n_tokens, &rows)) {
    return false;
  }
  return DenseF16SsmGemm(w, x, conv_w, history, qkvz, convolved, n_tokens, m, k,
                         channels, kernel, stream, rows, z_stream, z_start);
}

bool HcMixEpilogueQ8_1(const float* xn, const float* gate,
                       const float* inject_w, float* mixed, float* inject,
                       void* rows, std::uint32_t n_tokens, std::uint32_t hidden,
                       std::uint32_t streams, hipStream_t stream) {
  if (!UnpaddedQ8(hidden)) {
    return false;
  }
  HcMixEpilogue(xn, gate, inject_w, mixed, inject, n_tokens, hidden, streams,
                stream, rows);
  return true;
}

void HcCombineSteered(float* res, const float* block_out, const float* inject,
                      std::uint32_t inject_parts, const float* gamma, float* xn,
                      std::uint32_t n_tokens, std::uint32_t hidden,
                      std::uint32_t streams, float eps, hipStream_t stream,
                      bool decode, const float* steer_v,
                      float steer_coefficient, bool steer_ablate) {
  HcCombine(res, block_out, inject, inject_parts, gamma, xn, n_tokens, hidden,
            streams, eps, stream, decode,
            Steer(steer_v, steer_coefficient, steer_ablate));
}

bool HcCombineQ8_1Rows(float* res, const float* block_out, const float* inject,
                       std::uint32_t inject_parts, const float* gamma,
                       float* xn, void* xn_rows, std::uint32_t n_tokens,
                       std::uint32_t hidden, std::uint32_t streams, float eps,
                       const float* steer_v, float steer_coefficient,
                       bool steer_ablate, hipStream_t stream) {
  if (!UnpaddedQ8(hidden * streams)) {
    return false;
  }
  return HcCombineQ8_1(res, block_out, inject, inject_parts, gamma, xn, xn_rows,
                       n_tokens, hidden, streams, eps, stream,
                       Steer(steer_v, steer_coefficient, steer_ablate));
}

void HcCombineF16Plain(float* res, const float* block_out, const float* inject,
                       std::uint32_t inject_parts, const float* gamma,
                       __half* xn, void* xn_q8, std::uint32_t n_tokens,
                       std::uint32_t hidden, std::uint32_t streams, float eps,
                       const float* steer_v, float steer_coefficient,
                       bool steer_ablate, hipStream_t stream) {
  // Without `defer_w` the result only reports that nothing was deferred.
  (void)HcCombineF16(res, block_out, inject, inject_parts, gamma, xn, xn_q8,
                     n_tokens, hidden, streams, eps, stream, nullptr, nullptr,
                     nullptr, nullptr,
                     Steer(steer_v, steer_coefficient, steer_ablate));
}

bool HcCombineMoeF16Plain(float* res, const __half* expert_out,
                          const float* weights, const float* shared_out,
                          const float* gate, std::uint32_t gate_stride,
                          std::uint32_t used, const float* inject,
                          std::uint32_t inject_parts, const float* gamma,
                          __half* xn, void* xn_q8, std::uint32_t n_tokens,
                          std::uint32_t hidden, std::uint32_t streams,
                          float eps, void* res16, bool res16_in,
                          const float* steer_v, float steer_coefficient,
                          bool steer_ablate, hipStream_t stream) {
  return HcCombineMoeF16(res, expert_out, weights, shared_out, gate,
                         gate_stride, used, inject, inject_parts, gamma, xn,
                         xn_q8, n_tokens, hidden, streams, eps, stream, nullptr,
                         nullptr, nullptr, nullptr,
                         static_cast<std::uint16_t*>(res16),
                         res16 != nullptr && res16_in,
                         Steer(steer_v, steer_coefficient, steer_ablate));
}

bool SiluScaleQ8_1Rows(float* x, float scale, void* rows, std::uint32_t n,
                       std::uint32_t k, hipStream_t stream) {
  if (!FitsInt(k)) {
    return false;
  }
  // Rows padded to the tier's width, as the C++ executor's lo_q8_cols.
  const auto padded = static_cast<std::uint32_t>(
      qwen4exp_mmq_q8_1_bytes(1, static_cast<int>(k)) / 36 * 32);
  return SiluScaleQ8_1(x, scale, n, k, padded, rows, stream);
}

bool SigmoidMulQ8_1Rows(float* x, const float* g, void* rows, std::uint32_t n,
                        std::uint32_t k, hipStream_t stream) {
  if (!UnpaddedQ8(k)) {
    return false;
  }
  return SigmoidMulQ8_1(x, g, static_cast<std::size_t>(n) * k, rows, stream);
}

bool HcCombineF16Deferred(float* res, float* block_out, float* inject,
                          std::uint32_t inject_parts, const float* gamma,
                          __half* xn, void* xn_q8, std::uint32_t n_tokens,
                          std::uint32_t hidden, std::uint32_t streams,
                          float eps, float* defer_w, const float* inject_w,
                          const void* res16, const float* steer_v,
                          float steer_coefficient, bool steer_ablate,
                          hipStream_t stream) {
  // Launches nothing unless the four-stream kernel defers; the plain
  // combine is hc_combine_f16.
  if (streams != 4 || hidden % 128 != 0 || hidden > 2560 ||
      defer_w == nullptr || (inject_w != nullptr && gamma == nullptr)) {
    return false;
  }
  return HcCombineF16(res, block_out, inject, inject_parts, gamma, xn, xn_q8,
                      n_tokens, hidden, streams, eps, stream, defer_w,
                      inject_w != nullptr ? inject : nullptr, inject_w,
                      static_cast<const std::uint16_t*>(res16),
                      Steer(steer_v, steer_coefficient, steer_ablate));
}

void ExpandRes16Rows(const void* src, float* dst, std::size_t count,
                     hipStream_t stream) {
  ExpandRes16(static_cast<const std::uint16_t*>(src), dst, count, stream);
}

bool HcCombineMoeF16Prior(float* res, const __half* expert_out,
                          const float* weights, const float* shared_out,
                          const float* gate, std::uint32_t gate_stride,
                          std::uint32_t used, float* inject,
                          std::uint32_t inject_parts, const float* gamma,
                          __half* xn, void* xn_q8, std::uint32_t n_tokens,
                          std::uint32_t hidden, std::uint32_t streams,
                          float eps, const float* prior_out,
                          const float* prior_w, const float* inject_w,
                          void* res16, bool res16_in, const float* steer_v,
                          float steer_coefficient, bool steer_ablate,
                          hipStream_t stream) {
  return HcCombineMoeF16(
      res, expert_out, weights, shared_out, gate, gate_stride, used, inject,
      inject_parts, gamma, xn, xn_q8, n_tokens, hidden, streams, eps, stream,
      prior_out, prior_w, inject_w != nullptr ? inject : nullptr, inject_w,
      static_cast<std::uint16_t*>(res16), res16 != nullptr && res16_in,
      Steer(steer_v, steer_coefficient, steer_ablate));
}

bool DenseF16GemmStrided(const void* w, const __half* x, float* out,
                         std::size_t batch, std::size_t m, std::size_t k,
                         std::size_t input_stride, hipStream_t stream) {
  return DenseF16Gemm(w, x, out, batch, m, k, stream, input_stride);
}

bool GatedDeltaNetBatchRows(
    void* items_slot, const float* const* qkv, std::uint32_t qkv_stride,
    const float* const* z, std::uint32_t z_stride,
    const float* const* alpha_beta, const float* conv_w, const float* a,
    const float* dt, const float* norm_w, float* const* conv_state,
    float* const* conv_scratch, float* const* qn, float* const* kn,
    float* const* raw, float* const* state, float* out,
    float* const* state_0, float* const* state_1, float* const* state_2,
    float* const* state_3, float* const* state_4, float* const* state_5,
    float* const* state_6, float* const* conv_0, float* const* conv_1,
    float* const* conv_2, float* const* conv_3, float* const* conv_4,
    float* const* conv_5, float* const* conv_6, float* const* ring,
    const std::uint32_t* chain_start, const std::uint32_t* chain_rows,
    const std::uint32_t* chain_flush, const std::uint32_t* n_tokens,
    std::uint32_t count, std::uint32_t k_heads, std::uint32_t v_heads,
    float eps, const std::uint32_t* out_row, std::uint32_t out_rows,
    void* out_q8, std::uint32_t* fused_state, hipStream_t stream) {
  // The batch kernels keep up to eight tokens per thread in registers.
  constexpr std::uint32_t kMaxTokens = 8;
  if (count == 0 || count > 8) {
    return false;
  }
  const std::size_t value_dim = std::size_t{v_heads} * 128;
  float* const* state_rows[] = {state_0, state_1, state_2, state_3,
                                state_4, state_5, state_6};
  float* const* conv_rows[] = {conv_0, conv_1, conv_2, conv_3,
                               conv_4, conv_5, conv_6};
  static_assert(std::size(state_rows) == kRollbackCapacity);
  GdnBatchItem items[8]{};
  std::uint32_t max_tokens = 0;
  for (std::uint32_t i = 0; i < count; ++i) {
    const std::uint32_t n = n_tokens[i];
    if (n == 0 || n > kMaxTokens || out_row[i] > out_rows ||
        n > out_rows - out_row[i]) {
      return false;
    }
    const bool chained = ring[i] != nullptr;
    // A chain stays within its ring (GdnChainWords); a plain request has
    // none.
    if (chained ? chain_start[i] >= kGdnChainSlots ||
                      chain_rows[i] > kGdnChainRows || chain_flush[i] > 1
                : chain_start[i] != 0 || chain_rows[i] != 0 ||
                      chain_flush[i] != 0) {
      return false;
    }
    const bool rows = (chained ? conv_rows[0][i] : state_rows[0][i]) != nullptr;
    for (std::uint32_t r = 0; r < kRollbackCapacity; ++r) {
      const bool state_row = state_rows[r][i] != nullptr;
      const bool conv_row = conv_rows[r][i] != nullptr;
      // Rows only with the full state, both lists alike (a chain keeps its
      // update rows in the ring instead of state rows), and every proper
      // prefix covered.
      if (state_row != (conv_row && !chained) || (conv_row && !rows) ||
          (rows && r + 1 < n && !conv_row)) {
        return false;
      }
    }
    auto& item = items[i];
    item = {qkv[i],
            z[i],
            alpha_beta[i],
            conv_state[i],
            conv_scratch[i],
            qn[i],
            kn[i],
            raw[i],
            state[i],
            out + out_row[i] * value_dim,
            {},
            {},
            n,
            ring[i],
            nullptr,
            {0, chain_start[i], chain_rows[i], chain_flush[i]}};
    for (std::uint32_t r = 0; r < kRollbackCapacity; ++r) {
      item.state_snapshots.rows[r] = state_rows[r][i];
      item.conv_snapshots.rows[r] = conv_rows[r][i];
    }
    max_tokens = std::max(max_tokens, n);
  }
  // The host addresses the slot at its device address (checked by the
  // launcher) and no queued work still reads it (the contract), so the
  // kernels read what the host writes here, as from the C++ executor's
  // batch_gdn_host_.
  static_assert(sizeof(GdnBatchItem) == 232);
  auto* slot = static_cast<GdnBatchItem*>(items_slot);
  std::copy_n(items, count, slot);
  return GatedDeltaNetBatch(slot, count, max_tokens, (1U << count) - 1,
                            qkv_stride, z_stride, conv_w, a, dt, norm_w,
                            k_heads, v_heads, eps, stream,
                            out_q8 != nullptr ? out : nullptr, out_q8,
                            fused_state);
}

bool RestoreGdnStateRows(float* state, const float* first,
                         const float* const* rest, std::uint32_t rest_count,
                         std::uint32_t keep, std::uint32_t k_heads,
                         std::uint32_t v_heads, hipStream_t stream) {
  if (keep == 0 || keep > rest_count + 1 ||
      rest_count + 1 > kRollbackCapacity) {
    return false;
  }
  // The kernel only reads the rows.
  RollbackRows rows;
  rows.rows[0] = const_cast<float*>(first);
  for (std::uint32_t i = 0; i < rest_count; ++i) {
    rows.rows[i + 1] = const_cast<float*>(rest[i]);
  }
  RestoreGdnState(state, rows, keep, k_heads, v_heads, stream);
  return true;
}

bool RestoreGdnLayersRows(
    float* const* state, float* const* conv_state, const float* const* conv_src,
    const float* const* state_0, const float* const* state_1,
    const float* const* state_2, const float* const* state_3,
    const float* const* state_4, const float* const* state_5,
    const float* const* state_6, std::uint32_t layers, std::uint32_t keep,
    std::uint32_t k_heads, std::uint32_t v_heads, std::uint32_t conv_elems,
    hipStream_t stream) {
  if (layers > static_cast<std::uint32_t>(GdnRestoreLayers::kMax) ||
      keep == 0 || keep > kRollbackCapacity) {
    return false;
  }
  const float* const* rows[] = {state_0, state_1, state_2, state_3,
                                state_4, state_5, state_6};
  static_assert(std::size(rows) == kRollbackCapacity);
  GdnRestoreLayers batch;
  for (std::uint32_t l = 0; l < layers; ++l) {
    batch.state[l] = state[l];
    batch.conv[l] = conv_state[l];
    batch.conv_src[l] = conv_src[l];
    // The kernel reads the rows before `keep`, and only reads them.
    for (std::uint32_t r = 0; r < keep; ++r) {
      if (rows[r][l] == nullptr) {
        return false;
      }
      batch.rows[l].rows[r] = const_cast<float*>(rows[r][l]);
    }
  }
  batch.count = static_cast<int>(layers);
  return RestoreGdnLayers(batch, keep, k_heads, v_heads, conv_elems, stream);
}

bool PrefetchRangesRows(const void* a, std::size_t a_bytes, const void* b,
                        std::size_t b_bytes, const void* c, std::size_t c_bytes,
                        std::uint32_t blocks, hipStream_t stream) {
  PrefetchRanges ranges;
  for (const auto& [data, bytes] :
       {std::pair{a, a_bytes}, std::pair{b, b_bytes}, std::pair{c, c_bytes}}) {
    if (data == nullptr || bytes == 0) {
      continue;
    }
    // The kernel reads 16-byte words.
    if (reinterpret_cast<std::uintptr_t>(data) % 16 != 0 || bytes % 16 != 0) {
      return false;
    }
    ranges.data[ranges.count] = data;
    ranges.bytes[ranges.count++] = bytes;
  }
  PrefetchRangesKernelLaunch(ranges, blocks, stream);
  return true;
}

void ArgmaxFlat(const float* logits, void* scratch, std::int32_t* out,
                std::uint32_t n_tokens, std::uint32_t vocab,
                hipStream_t stream) {
  Argmax(logits, static_cast<ArgmaxCandidate*>(scratch), out, n_tokens, vocab,
         stream);
}

void ArgmaxConfidenceFlat(const float* logits, std::uint32_t* row,
                          std::uint32_t vocab, hipStream_t stream) {
  ArgmaxConfidence(logits, reinterpret_cast<std::int32_t*>(row), vocab, stream);
}

namespace {

/// The kernels' penalty rows: the triples and each row's end (row 0 starts
/// at 0).
GreedyPenaltyRows PenaltyRows(const std::uint32_t* penalties,
                              const std::uint32_t (&ends)[7]) {
  static_assert(sizeof(sampling::TokenPenalty) == 3 * sizeof(std::uint32_t));
  GreedyPenaltyRows rows{};
  rows.penalties = reinterpret_cast<const sampling::TokenPenalty*>(penalties);
  std::copy(std::begin(ends), std::end(ends), rows.offsets + 1);
  return rows;
}

}  // namespace

bool PenalizedArgmaxFlat(const float* logits, const std::uint32_t* penalties,
                         std::uint32_t end_0, std::uint32_t end_1,
                         std::uint32_t end_2, std::uint32_t end_3,
                         std::uint32_t end_4, std::uint32_t end_5,
                         std::uint32_t end_6, float repeat, float frequency,
                         float presence, void* partial, void* out,
                         std::uint32_t rows, std::uint32_t vocab,
                         hipStream_t stream) {
  if (rows == 0 || rows > 7 || vocab == 0) {
    return false;
  }
  const std::uint32_t ends[7] = {end_0, end_1, end_2, end_3,
                                 end_4, end_5, end_6};
  PenalizedArgmax(logits, PenaltyRows(penalties, ends), repeat, frequency,
                  presence, static_cast<PenaltyArgmaxCandidate*>(partial),
                  static_cast<ArgmaxCandidate*>(out), rows, vocab, stream);
  return true;
}

void GatherArgmaxCandidatesFlat(const float* logits, const std::uint32_t* ids,
                                void* out, std::uint32_t rows,
                                std::uint32_t vocab, hipStream_t stream) {
  GatherArgmaxCandidates(logits, ids, static_cast<ArgmaxCandidate*>(out), rows,
                         vocab, stream);
}

bool VerificationCandidatesFlat(
    const float* logits, const std::uint32_t* penalties, std::uint32_t end_0,
    std::uint32_t end_1, std::uint32_t end_2, std::uint32_t end_3,
    std::uint32_t end_4, std::uint32_t end_5, std::uint32_t end_6,
    std::uint32_t* ids, std::uint32_t* scratch_ids, void* out,
    std::uint32_t rows, std::uint32_t vocab, const std::uint32_t* allowed_masks,
    std::uint32_t mask_stride, std::uint32_t mask_active, hipStream_t stream) {
  if (rows == 0 || rows > 7 || vocab == 0 || (mask_active >> rows) != 0) {
    return false;
  }
  // The first tile pass reads word row * mask_stride + id / 32 of every
  // active row for id < vocab.
  if (allowed_masks != nullptr &&
      mask_stride < vocab / 32 + (vocab % 32 != 0)) {
    return false;
  }
  const std::uint32_t ends[7] = {end_0, end_1, end_2, end_3,
                                 end_4, end_5, end_6};
  VerificationCandidates(logits, PenaltyRows(penalties, ends), ids, scratch_ids,
                         static_cast<sampling::LogitCandidate*>(out), rows,
                         vocab, stream, allowed_masks, mask_stride,
                         mask_active);
  return true;
}

void MtpTopCandidatesPacked(const float* logits, std::uint32_t* ids,
                            std::uint32_t* scratch_ids, std::uint32_t vocab,
                            hipStream_t stream) {
  MtpTopCandidates(logits, ids, scratch_ids,
                   reinterpret_cast<float*>(ids + kMtpCandidates), vocab,
                   stream);
}

bool PrepareDecodeKernels(hipStream_t stream) {
  (void)stream;
  return MmqReady() && PrepareW8A8GemmWave64() == hipSuccess;
}

void MmqReleaseStream(hipStream_t stream) {
  qwen4exp_mmq_release_stream(stream);
}

bool MmqQuantizeQ8_1(const float* x, void* x_q8, std::uint32_t n,
                     std::uint32_t k, hipStream_t stream) {
  return MmqReady() && FitsInt(n) && FitsInt(k) &&
         qwen4exp_mmq_quantize_q8_1(x, x_q8, static_cast<int>(n),
                               static_cast<int>(k), stream) == 0;
}

bool MmqQ8DenseVec(const void* w, const void* x_q8, float* out, std::uint32_t m,
                   std::uint32_t n, std::uint32_t k, hipStream_t stream) {
  return MmqReady() && FitsInt(m) && FitsInt(n) && FitsInt(k) &&
         qwen4exp_mmq_q8_0_dense_vec_preq(w, nullptr, x_q8, out, static_cast<int>(m),
                                     static_cast<int>(n), static_cast<int>(k),
                                     stream) == 0;
}

bool MmqQ8GatedDenseVec(const void* up, const void* gate, const void* x_q8,
                        float* out, std::uint32_t m, std::uint32_t n,
                        std::uint32_t k, hipStream_t stream) {
  return MmqReady() && FitsInt(m) && FitsInt(n) && FitsInt(k) &&
         qwen4exp_mmq_q8_0_dense_vec_preq(up, gate, x_q8, out, static_cast<int>(m),
                                     static_cast<int>(n), static_cast<int>(k),
                                     stream) == 0;
}

bool MmqQ4KDenseVec(const void* w, const void* x_q8, float* out,
                    std::uint32_t m, std::uint32_t n, std::uint32_t k,
                    hipStream_t stream) {
  return MmqReady() && FitsInt(m) && FitsInt(n) && FitsInt(k) &&
         qwen4exp_mmq_q4_K_dense_vec_preq(w, x_q8, out, static_cast<int>(m),
                                     static_cast<int>(n), static_cast<int>(k),
                                     stream) == 0;
}

bool MmqQ6KDenseVec(const void* w, const void* x_q8, float* out,
                    std::uint32_t m, std::uint32_t n, std::uint32_t k,
                    hipStream_t stream) {
  return MmqReady() && FitsInt(m) && FitsInt(n) && FitsInt(k) &&
         qwen4exp_mmq_q6_K_dense_vec_preq(w, x_q8, out, static_cast<int>(m),
                                     static_cast<int>(n), static_cast<int>(k),
                                     stream) == 0;
}

bool MmqQ6KHead(const void* w, const void* x_q8, float* out, std::uint32_t m,
                std::uint32_t n, std::uint32_t k, hipStream_t stream) {
  return MmqReady() && FitsInt(m) && FitsInt(n) && FitsInt(k) &&
         qwen4exp_mmq_q6_K_head_wmma_preq(w, x_q8, out, static_cast<int>(m),
                                          static_cast<int>(n),
                                          static_cast<int>(k), stream) == 0;
}

bool MmqMoeVec(WeightType type, const void* w, const float* x,
               const std::int32_t* ids, float* out, std::uint32_t m,
               std::uint32_t k, std::uint32_t n_tokens, std::uint32_t n_experts,
               std::uint32_t n_used, void* scratch, std::size_t scratch_bytes,
               hipStream_t stream) {
  const Shape shape(m, k, n_tokens, n_experts, n_used);
  const Scratch scope(scratch, scratch_bytes);
  return shape.valid && scope.valid &&
         qwen4exp_mmq_moe_vec(static_cast<int>(type), w, x, ids, out, shape.m,
                         shape.k, shape.tokens, shape.experts, shape.used,
                         stream) == 0;
}

bool MmqMoeVecPair(WeightType type, const void* w_a, const void* w_b,
                   const float* x, const std::int32_t* ids, float* out_a,
                   float* out_b, std::uint32_t m, std::uint32_t k,
                   std::uint32_t n_tokens, std::uint32_t n_experts,
                   std::uint32_t n_used, void* scratch,
                   std::size_t scratch_bytes, hipStream_t stream) {
  const Shape shape(m, k, n_tokens, n_experts, n_used);
  const Scratch scope(scratch, scratch_bytes);
  return shape.valid && scope.valid &&
         qwen4exp_mmq_moe_vec(static_cast<int>(type), w_a, x, ids, out_a, shape.m,
                         shape.k, shape.tokens, shape.experts, shape.used,
                         stream, w_b, out_b) == 0;
}

bool MmqMoeGatedVec(WeightType type, const void* gate, const void* up,
                    const float* x, const std::int32_t* ids, float* out,
                    std::uint32_t m, std::uint32_t k, std::uint32_t n_tokens,
                    std::uint32_t n_experts, std::uint32_t n_used,
                    void* scratch, std::size_t scratch_bytes,
                    hipStream_t stream) {
  const Shape shape(m, k, n_tokens, n_experts, n_used);
  const Scratch scope(scratch, scratch_bytes);
  return shape.valid && scope.valid &&
         qwen4exp_mmq_moe_gated_vec(static_cast<int>(type), gate, up, x, ids, out,
                               shape.m, shape.k, shape.tokens, shape.experts,
                               shape.used, stream) == 0;
}

bool MmqQ8MoeGatedVec(WeightType type, const void* gate, const void* up,
                      const void* x_q8, const std::int32_t* ids, float* out,
                      std::uint32_t m, std::uint32_t k, std::uint32_t n_tokens,
                      std::uint32_t n_experts, std::uint32_t n_used,
                      void* scratch, std::size_t scratch_bytes,
                      hipStream_t stream) {
  const Shape shape(m, k, n_tokens, n_experts, n_used);
  const Scratch scope(scratch, scratch_bytes);
  return shape.valid && scope.valid &&
         qwen4exp_mmq_moe_gated_vec_preq(static_cast<int>(type), gate, up, x_q8, ids,
                                    out, shape.m, shape.k, shape.tokens,
                                    shape.experts, shape.used, stream) == 0;
}

bool MmqMoeGatedDownVec(WeightType gate_type, const void* gate, const void* up,
                        const void* x_q8, const std::int32_t* ids,
                        float* gate_out, WeightType down_type, const void* down,
                        float* down_out, std::uint32_t m, std::uint32_t k,
                        std::uint32_t n_experts, std::uint32_t n_used,
                        std::uint32_t* counters, void* scratch,
                        std::size_t scratch_bytes, hipStream_t stream) {
  const Shape shape(m, k, 1, n_experts, n_used);
  const Scratch scope(scratch, scratch_bytes);
  return shape.valid && scope.valid &&
         qwen4exp_mmq_moe_gated_down_vec(
             static_cast<int>(gate_type), gate, up, x_q8, ids, gate_out,
             static_cast<int>(down_type), down, down_out, shape.m, shape.k,
             shape.experts, shape.used, counters, stream) == 0;
}

bool MmqMoeTiled(WeightType type, const void* w, const float* x,
                 const std::int32_t* ids, float* out, std::uint32_t m,
                 std::uint32_t k, std::uint32_t n_tokens,
                 std::uint32_t n_experts, std::uint32_t n_used,
                 std::uint32_t max_rows, std::uint32_t tile_cols, void* scratch,
                 std::size_t scratch_bytes, hipStream_t stream) {
  const Shape shape(m, k, n_tokens, n_experts, n_used);
  if (!shape.valid || !FitsInt(max_rows) || !FitsInt(tile_cols)) {
    return false;
  }
  const Scratch scope(scratch, scratch_bytes);
  if (!scope.valid) {
    return false;
  }
  qwen4exp_mmq_set_routed_max_expert_rows(static_cast<int>(max_rows));
  qwen4exp_mmq_set_routed_tile_cols(static_cast<int>(tile_cols));
  int status = -1;
  switch (type) {
    case WeightType::kQ4_K:
      status =
          qwen4exp_mmq_q4_K_moe_raw(w, x, ids, out, shape.m, shape.k, shape.tokens,
                               shape.experts, shape.used, stream);
      break;
    case WeightType::kQ5_K:
      status =
          qwen4exp_mmq_q5_K_moe_raw(w, x, ids, out, shape.m, shape.k, shape.tokens,
                               shape.experts, shape.used, stream);
      break;
    case WeightType::kQ5_1:
      status =
          qwen4exp_mmq_q5_1_moe_raw(w, x, ids, out, shape.m, shape.k, shape.tokens,
                               shape.experts, shape.used, stream);
      break;
    case WeightType::kQ8_0:
      status =
          qwen4exp_mmq_q8_0_moe_raw(w, x, ids, out, shape.m, shape.k, shape.tokens,
                               shape.experts, shape.used, stream);
      break;
    case WeightType::kQ6_K:
      status =
          qwen4exp_mmq_q6_K_moe_raw(w, x, ids, out, shape.m, shape.k, shape.tokens,
                               shape.experts, shape.used, stream);
      break;
    default:
      break;
  }
  return status == 0;
}

bool MmqQ4KMoePairTiled(const void* w_a, const void* w_b, const float* x,
                        const std::int32_t* ids, float* out_a, float* out_b,
                        std::uint32_t m, std::uint32_t k,
                        std::uint32_t n_tokens, std::uint32_t n_experts,
                        std::uint32_t n_used, std::uint32_t max_rows,
                        std::uint32_t tile_cols, void* scratch,
                        std::size_t scratch_bytes, hipStream_t stream) {
  const Shape shape(m, k, n_tokens, n_experts, n_used);
  if (!shape.valid || !FitsInt(max_rows) || !FitsInt(tile_cols)) {
    return false;
  }
  const Scratch scope(scratch, scratch_bytes);
  if (!scope.valid) {
    return false;
  }
  qwen4exp_mmq_set_routed_max_expert_rows(static_cast<int>(max_rows));
  qwen4exp_mmq_set_routed_tile_cols(static_cast<int>(tile_cols));
  return qwen4exp_mmq_q4_K_moe_pair_unique(w_a, w_b, x, ids, out_a, out_b, shape.m,
                                      shape.k, shape.tokens, shape.experts,
                                      shape.used, stream) == 0;
}

namespace {

YarnRope Yarn(std::uint32_t enabled, float low, float high, float inv_factor,
              float mscale) {
  return {enabled, low, high, inv_factor, mscale};
}

}  // namespace

bool AttentionF16GemmYarn(
    const void* weights, const __half* input, const float* q_gamma,
    const float* k_gamma, float* query, float* gate, __half* keys,
    __half* values, std::uint32_t n_tokens, const std::uint32_t* position,
    float theta, float eps, std::uint32_t heads, std::uint32_t hidden,
    hipStream_t stream, const qwen::vision::DeviceRope* rope,
    std::uint32_t yarn_enabled, float yarn_low, float yarn_high,
    float yarn_inv_factor, float yarn_mscale) {
  return AttentionF16Gemm(
      weights, input, q_gamma, k_gamma, query, gate, keys, values, n_tokens,
      position, theta, eps, heads, hidden, stream, rope,
      Yarn(yarn_enabled, yarn_low, yarn_high, yarn_inv_factor, yarn_mscale));
}

bool PrepareAttentionYarn(
    const float* packed, std::uint32_t stride, const float* q_gamma,
    const float* k_gamma, float* q, float* gate, __half* k_cache,
    __half* v_cache, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t d, std::uint32_t rotary_dim,
    const std::uint32_t* start_pos, float theta, float eps, hipStream_t stream,
    const qwen::vision::DeviceRope* rope, bool prefill,
    std::uint32_t yarn_enabled, float yarn_low, float yarn_high,
    float yarn_inv_factor, float yarn_mscale) {
  return PrepareAttention(
      packed, stride, q_gamma, k_gamma, q, gate, k_cache, v_cache, n_tokens,
      heads, kv_heads, d, rotary_dim, start_pos, theta, eps, stream, rope,
      prefill,
      Yarn(yarn_enabled, yarn_low, yarn_high, yarn_inv_factor, yarn_mscale));
}

void RopeYarn(float* x, std::uint32_t n_tokens, std::uint32_t heads,
              std::uint32_t d, std::uint32_t rotary_dim,
              const std::uint32_t* start_pos, float theta, hipStream_t stream,
              const qwen::vision::DeviceRope* rope, std::uint32_t yarn_enabled,
              float yarn_low, float yarn_high, float yarn_inv_factor,
              float yarn_mscale) {
  Rope(x, n_tokens, heads, d, rotary_dim, start_pos, theta, stream, rope,
       Yarn(yarn_enabled, yarn_low, yarn_high, yarn_inv_factor, yarn_mscale));
}

void PoolIndexerBlocksYarn(
    const float* raw_keys, const float* gamma, __half* blocks,
    const std::uint32_t* first_block, const std::uint32_t* start_pos,
    std::uint32_t n_tokens, std::uint32_t grid_blocks, std::uint32_t ratio,
    std::uint32_t dim, std::uint32_t rotary_dim, float theta, float eps,
    std::uint32_t capacity, hipStream_t stream,
    const qwen::vision::DeviceRope* rope, std::uint32_t yarn_enabled,
    float yarn_low, float yarn_high, float yarn_inv_factor, float yarn_mscale) {
  PoolIndexerBlocks(
      raw_keys, gamma, blocks, first_block, start_pos, n_tokens, grid_blocks,
      ratio, dim, rotary_dim, theta, eps, capacity, stream, rope,
      Yarn(yarn_enabled, yarn_low, yarn_high, yarn_inv_factor, yarn_mscale));
}

void RerotateKeysYarn(const __half* source, __half* destination,
                      std::uint32_t first_row, std::uint32_t n_rows,
                      std::uint32_t heads, std::uint32_t head_dim,
                      std::uint32_t rotary, std::uint32_t pos_stride,
                      float theta, const qwen::vision::DeviceRope* rope,
                      std::uint32_t from_enabled, float from_low,
                      float from_high, float from_inv_factor, float from_mscale,
                      std::uint32_t to_enabled, float to_low, float to_high,
                      float to_inv_factor, float to_mscale,
                      hipStream_t stream) {
  RerotateKeys(
      source, destination, first_row, n_rows, heads, head_dim, rotary,
      pos_stride, theta, rope,
      Yarn(from_enabled, from_low, from_high, from_inv_factor, from_mscale),
      Yarn(to_enabled, to_low, to_high, to_inv_factor, to_mscale), stream);
}

bool GatedDeltaNetFusedRows(
    const float* qkv, std::uint32_t qkv_stride, const float* z,
    std::uint32_t z_stride, float* alpha_beta, const float* conv_w,
    const float* a, const float* dt, const float* norm_w, float* conv_state,
    float* conv_scratch, float* qn, float* kn, float* raw, float* state,
    float* out, void* out_rows, float* state_0, float* state_1, float* state_2,
    float* state_3, float* state_4, float* state_5, float* state_6,
    float* conv_0, float* conv_1, float* conv_2, float* conv_3, float* conv_4,
    float* conv_5, float* conv_6, std::uint32_t snapshot_rows, const void* ab_w,
    WeightType ab_type, const float* ab_x, std::uint32_t ab_k,
    const std::uint32_t* keep, const std::uint32_t* chain, float* ring,
    void* table, std::uint32_t pending_rows, std::uint32_t n_tokens,
    std::uint32_t k_heads, std::uint32_t v_heads, float eps,
    std::uint32_t* fused_state, std::size_t fused_state_words,
    hipStream_t stream) {
  constexpr std::uint32_t kDim = 128;
  const std::uint32_t channels = (2 * k_heads + v_heads) * kDim;
  // The shapes GatedDeltaNet gives its fused decode route.
  if (fused_state == nullptr ||
      fused_state_words * sizeof(std::uint32_t) < GdnFusedStateBytes() ||
      n_tokens == 0 || n_tokens > 8 || channels % 256 != 0 || v_heads > 64 ||
      (out_rows != nullptr && (v_heads * kDim) % 512 != 0)) {
    return false;
  }
  float* const states[] = {state_0, state_1, state_2, state_3,
                           state_4, state_5, state_6};
  float* const convs[] = {conv_0, conv_1, conv_2, conv_3,
                          conv_4, conv_5, conv_6};
  static_assert(std::size(states) == kRollbackCapacity);
  std::uint32_t present = 0;
  while (present < kRollbackCapacity && states[present] != nullptr &&
         convs[present] != nullptr) {
    ++present;
  }
  for (std::uint32_t r = present; r < kRollbackCapacity; ++r) {
    if (states[r] != nullptr || convs[r] != nullptr) {
      return false;
    }
  }
  if ((snapshot_rows != 0 &&
       (snapshot_rows + 1 < n_tokens || snapshot_rows > present)) ||
      (keep != nullptr && present < pending_rows) ||
      (keep == nullptr && ring != nullptr)) {
    return false;
  }
  RollbackRows state_rows;
  RollbackRows conv_rows;
  for (std::uint32_t r = 0; r < snapshot_rows; ++r) {
    state_rows.rows[r] = states[r];
    conv_rows.rows[r] = convs[r];
  }
  GdnPending pending;
  if (keep != nullptr) {
    // Every row a word may name, read at run time: the kernel reads the
    // state rows before `keep` and history row `keep` - 1 or `chain[0]` - 1.
    // The host addresses the table at its device address (checked by the
    // launcher) and no queued work reads other rows from it (the contract).
    // Any history word within its bound names memory of the launch: past
    // the given rows the last one, without rows (a session that never
    // verifies, whose words stay 0) the history itself.
    float* words[kGdnPendingTableWords];
    for (std::uint32_t r = 0; r < kRollbackCapacity; ++r) {
      words[r] = r < present ? states[r] : nullptr;
    }
    for (std::size_t r = 0; r < kGdnChainSlots; ++r) {
      words[kRollbackCapacity + r] =
          present == 0 ? conv_state
                       : convs[std::min<std::size_t>(r, present - 1)];
    }
    static_assert(sizeof(words) ==
                  sizeof(RollbackRows) + kGdnChainSlots * sizeof(float*));
    std::memcpy(table, words, sizeof(words));
    const auto* rows = static_cast<const RollbackRows*>(table);
    pending = {keep, rows, rows + 1,
               ring != nullptr ? reinterpret_cast<const GdnChainWords*>(chain)
                               : nullptr,
               ring};
  }
  const GdnAlphaBeta projection =
      ab_w != nullptr ? GdnAlphaBeta{ab_w, ab_type, ab_x, alpha_beta, ab_k}
                      : GdnAlphaBeta{};
  return GatedDeltaNet(qkv, qkv_stride, z, z_stride, alpha_beta, conv_w, a, dt,
                       norm_w, conv_state, conv_scratch, qn, kn, raw, state,
                       out, nullptr, state_rows, conv_rows, n_tokens, k_heads,
                       v_heads, kDim, 4, false, false, eps, stream, nullptr, {},
                       0, out_rows, nullptr, fused_state, projection, pending);
}

bool ApplyGdnChainsRows(float* const* state, const float* const* ring,
                        std::uint32_t layers, std::uint32_t start,
                        std::uint32_t rows, std::uint32_t k_heads,
                        std::uint32_t v_heads, hipStream_t stream) {
  if (layers > static_cast<std::uint32_t>(GdnChainLayers::kMax)) {
    return false;
  }
  GdnChainLayers chains;
  for (std::uint32_t l = 0; l < layers; ++l) {
    chains.state[l] = state[l];
    chains.ring[l] = ring[l];
  }
  chains.count = static_cast<int>(layers);
  ApplyGdnChains(chains, start, rows, k_heads, v_heads, stream);
  return true;
}

bool RouterFusedRows(const void* w, WeightType type, const float* x,
                     float* logits, std::int32_t* ids, float* weights,
                     std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                     std::uint32_t n_experts, std::uint32_t top_k,
                     std::uint32_t* state, std::size_t state_words,
                     hipStream_t stream) {
  return state_words * sizeof(std::uint32_t) >= RouterFusedStateBytes() &&
         RouterFused(w, type, x, logits, ids, weights, n_tokens, m, k,
                     n_experts, top_k, state, stream);
}

bool IndexerDecodeFusedRows(
    const void* wk, const void* wq, WeightType type, const float* x,
    std::uint32_t k, float* ik, float* iq, float* ring, const float* q_gamma,
    const float* k_gamma, __half* blocks, const std::uint32_t* first_block,
    const std::uint32_t* start_pos, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t dim, std::uint32_t ratio, std::uint32_t rotary_dim,
    float theta, float eps, std::uint32_t capacity, std::uint32_t pool_blocks,
    const qwen::vision::DeviceRope* rope, std::uint32_t yarn_enabled,
    float yarn_low, float yarn_high, float yarn_inv_factor, float yarn_mscale,
    std::uint32_t* state, std::size_t state_words, hipStream_t stream) {
  if (state_words * sizeof(std::uint32_t) < IndexerFusedStateBytes()) {
    return false;
  }
  return IndexerDecodeFused({.wk = wk,
                             .wq = wq,
                             .type = type,
                             .x = x,
                             .k = k,
                             .ik = ik,
                             .iq = iq,
                             .ring = ring,
                             .q_gamma = q_gamma,
                             .k_gamma = k_gamma,
                             .blocks = blocks,
                             .first_block = first_block,
                             .start_pos = start_pos,
                             .n_tokens = n_tokens,
                             .heads = heads,
                             .dim = dim,
                             .ratio = ratio,
                             .rotary_dim = rotary_dim,
                             .theta = theta,
                             .eps = eps,
                             .capacity = capacity,
                             .pool_blocks = pool_blocks,
                             .rope = rope,
                             .yarn = Yarn(yarn_enabled, yarn_low, yarn_high,
                                          yarn_inv_factor, yarn_mscale),
                             .state = state},
                            stream);
}

bool SketchQ4KRows(const void* q4k, void* codes, void* scales,
                   float* row_scales, std::uint32_t rows, std::uint32_t cols,
                   hipStream_t stream) {
  // One thread per 32-weight group, one block per row.
  if (cols % 256 != 0 || cols / 32 > 256 || rows == 0) {
    return false;
  }
  SketchQ4K(q4k, codes, scales, row_scales, rows, cols, stream);
  return true;
}

bool MmqQ4KSketchVec(const void* codes, const void* scales,
                     const float* row_scales, const void* w, const void* x_q8,
                     float* out, std::uint32_t* counters, std::uint32_t m,
                     std::uint32_t k, float margin, hipStream_t stream) {
  return MmqReady() && FitsInt(m) && FitsInt(k) &&
         qwen4exp_mmq_q4_K_sketch_vec_preq(codes, scales, row_scales, w, x_q8, out,
                                      counters, static_cast<int>(m),
                                      static_cast<int>(k), margin, stream) == 0;
}

bool MmqQ4KSketchRows(const void* codes, const void* scales,
                      const float* row_scales, const void* w,
                      const void* rows_q8, float* out, std::uint32_t* counters,
                      std::uint32_t m, std::uint32_t n, std::uint32_t k,
                      std::uint32_t out_stride, float margin,
                      hipStream_t stream) {
  // The launch contract's counter words (Q4K_SKETCH_COUNTERS).
  return MmqReady() && qwen4exp_mmq_q4_K_sketch_counters() == 10 && k == 2048 &&
         FitsInt(m) && FitsInt(out_stride) &&
         qwen4exp_mmq_q4_K_sketch_rows_preq(
             codes, scales, row_scales, w, rows_q8, out, counters,
             static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
             static_cast<int>(out_stride), margin, stream) == 0;
}

bool RouterBatchRows(const void* w, WeightType type, const float* x,
                     float* logits, std::int32_t* ids, float* weights,
                     std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                     std::uint32_t n_experts, std::uint32_t top_k,
                     std::uint32_t* state, std::size_t state_words,
                     std::int32_t* groups, std::int32_t* order,
                     hipStream_t stream) {
  return state_words * sizeof(std::uint32_t) >= RouterBatchStateBytes() &&
         RouterBatch(w, type, x, logits, ids, weights, n_tokens, m, k,
                     n_experts, top_k, state, groups, order, stream);
}

bool MmqMoeGatedVecRouted(WeightType type, const void* gate, const void* up,
                          const float* x, const void* x_q8,
                          const std::int32_t* ids, std::int32_t* groups,
                          float* out, std::uint32_t m, std::uint32_t k,
                          std::uint32_t n_tokens, std::uint32_t n_experts,
                          std::uint32_t n_used, void* scratch,
                          std::size_t scratch_bytes, hipStream_t stream) {
  const Shape shape(m, k, n_tokens, n_experts, n_used);
  const Scratch scope(scratch, scratch_bytes);
  return shape.valid && scope.valid &&
         qwen4exp_mmq_moe_gated_vec_routed(static_cast<int>(type), gate, up, x,
                                           x_q8, ids, groups, out, shape.m,
                                           shape.k, shape.tokens, shape.experts,
                                           shape.used, stream) == 0;
}

bool MmqMoeDownVecRouted(WeightType type, const void* w, const float* x,
                         const std::int32_t* ids, std::int32_t* order,
                         float* out, std::uint32_t m, std::uint32_t k,
                         std::uint32_t slots, std::uint32_t n_experts,
                         void* scratch, std::size_t scratch_bytes,
                         hipStream_t stream) {
  const Shape shape(m, k, slots, n_experts, 1);
  const Scratch scope(scratch, scratch_bytes);
  return shape.valid && scope.valid &&
         qwen4exp_mmq_moe_down_vec_routed(
             static_cast<int>(type), w, x, ids, order, out, shape.m, shape.k,
             shape.tokens, shape.experts, stream) == 0;
}

bool AttentionBatchRows(
    void* table_slot, __half* const* k_cache, __half* const* v_cache,
    float* const* ring, __half* const* blocks,
    const std::uint32_t* const* start_pos, const std::uint32_t* start_bound,
    const std::uint32_t* const* first_block, const std::uint32_t* first_bound,
    const std::uint32_t* n_tokens, const std::uint32_t* pool_blocks,
    std::uint32_t count, const float* qg, std::uint32_t stride,
    const float* q_gamma, const float* k_gamma, float* q, float* gate,
    const float* x, const void* wk, const void* wq, WeightType index_type,
    float* ik, float* iq, const float* iq_gamma, const float* ik_gamma,
    std::uint32_t* mask, float* scores, float* ctx, float* partials,
    std::uint32_t* lists, std::uint32_t* counts, std::uint32_t rows,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t rotary_dim, float theta, float eps, std::uint32_t hidden,
    std::uint32_t ratio, std::uint32_t iheads, std::uint32_t idim,
    std::uint32_t capacity, std::uint32_t pool_grid, std::uint32_t max_blocks,
    std::uint32_t budget, std::uint32_t top_k, std::uint32_t mask_words,
    bool sparse, hipStream_t stream) {
  // The tables' sizes (Executor::kAttentionBatchRows, kAttentionBatch-
  // Sessions) and the split count of a decode row (kAttnSplits).
  constexpr std::uint32_t kRows = 64, kSessions = 8, kSplits = 8;
  static_assert(sizeof(AttentionBatchRow) == 16 &&
                sizeof(AttentionBatchSession) == 56);
  (void)start_bound;
  (void)first_bound;
  // SmallGemmWholeRows' shapes for the indexer projections and the
  // geometry BatchAttentionLayer admits.
  const auto aligned = [](const void* p) {
    return reinterpret_cast<std::uintptr_t>(p) % 16 == 0;
  };
  const bool small = index_type == WeightType::kF32 ||
                     index_type == WeightType::kF16 ||
                     index_type == WeightType::kBF16;
  if (count == 0 || count > kSessions || rows == 0 || rows > kRows || !small ||
      !aligned(wk) || !aligned(wq) || !aligned(x) || hidden % 512 != 0 ||
      d != 256 || rotary_dim == 0 || rotary_dim > d || rotary_dim % 2 != 0 ||
      kv_heads == 0 || heads % kv_heads != 0 || (heads / kv_heads) % 4 != 0 ||
      stride < 2 * (heads + kv_heads) * d || ratio != 4 || iheads != 4 ||
      idim != 128 || capacity == 0 || (capacity & (capacity - 1)) != 0)
    return false;
  // The host writes the tables at the slot's device address (checked by
  // the launcher); no queued work still reads the slot (the contract).
  auto* table_rows = static_cast<AttentionBatchRow*>(table_slot);
  auto* sessions = reinterpret_cast<AttentionBatchSession*>(table_rows + kRows);
  std::uint32_t row = 0;
  for (std::uint32_t i = 0; i < count; ++i) {
    if (n_tokens[i] == 0 || n_tokens[i] > rows - row)
      return false;
    for (std::uint32_t t = 0; t < n_tokens[i]; ++t)
      table_rows[row++] = {start_pos[i], t, i};
    sessions[i] = {k_cache[i],
                   v_cache[i],
                   ring[i],
                   blocks[i],
                   start_pos[i],
                   first_block[i],
                   n_tokens[i],
                   pool_blocks[i]};
  }
  if (row != rows)
    return false;
  const AttentionBatchTable table{table_rows, sessions};
  if (!PrepareAttentionBatch(qg, stride, q_gamma, k_gamma, q, gate, rows, heads,
                             kv_heads, d, rotary_dim, theta, eps, table,
                             stream))
    return false;
  (void)SmallGemmWholeRows(wk, index_type, x, ik, rows, idim, hidden, stream);
  StoreRowsBatch(ik, rows, idim, capacity, table, stream);
  // Before the token budget the per-session route pools the completed blocks
  // but runs no indexer query or selection, and sweeps densely (Gufo #2151).
  if (!sparse) {
    PoolIndexerBlocksBatch(ik_gamma, count, pool_grid, ratio, idim, rotary_dim,
                           theta, eps, capacity, table, stream);
  } else {
    (void)SmallGemmWholeRows(wq, index_type, x, iq, rows, iheads * idim,
                             hidden, stream);
    RmsNormRows(iq, iq_gamma, iq, rows * iheads, idim, 1, eps, stream);
    RopeBatch(iq, rows, iheads, idim, rotary_dim, theta, table, stream);
    PoolIndexerBlocksBatch(ik_gamma, count, pool_grid, ratio, idim, rotary_dim,
                           theta, eps, capacity, table, stream);
    SelectBlocksBatch(iq, mask, scores, rows, iheads, idim, ratio, budget,
                      mask_words, max_blocks, table, stream);
  }
  AttentionBatch(q, sparse ? mask : nullptr, mask_words, ctx, partials, kSplits,
                 rows, heads, kv_heads, d, ratio, sparse ? lists : nullptr,
                 sparse ? counts : nullptr, sparse ? budget : 0, top_k, table,
                 stream);
  SigmoidMul(ctx, gate, std::size_t{rows} * heads * d, stream);
  return true;
}

// --- Gufo #2250: prompt selection at depth ---------------------------------

bool SelectBlocksDeepScratch(const float* q, const __half* blocks,
                             std::uint32_t* mask, std::uint32_t* scratch,
                             std::size_t scratch_words, std::uint32_t n_tokens,
                             const std::uint32_t* start_pos,
                             std::uint32_t first_token, std::uint32_t ratio,
                             std::uint32_t budget, std::uint32_t mask_words,
                             std::uint32_t max_blocks,
                             std::uint32_t live_blocks, hipStream_t stream) {
  if (scratch_words * sizeof(std::uint32_t) <
      SelectDeepScratchBytes(n_tokens)) {
    return false;
  }
  SelectBlocksDeep(q, blocks, mask, SelectDeepLayout(scratch, n_tokens),
                   n_tokens, start_pos, first_token, ratio, budget, mask_words,
                   max_blocks, live_blocks, stream);
  return true;
}

bool SelectBlocksDeepRows(const float* q, const __half* blocks,
                          std::uint32_t* mask, float* scores,
                          std::uint32_t n_tokens,
                          const std::uint32_t* start_pos,
                          std::uint32_t first_token, std::uint32_t heads,
                          std::uint32_t dim, std::uint32_t ratio,
                          std::uint32_t budget, std::uint32_t mask_words,
                          std::uint32_t max_blocks, std::uint32_t live_blocks,
                          const std::uint32_t* deep, std::size_t deep_words,
                          std::uint32_t deep_tokens, std::uint32_t deep_row,
                          hipStream_t stream) {
  if (deep_row > deep_tokens || n_tokens > deep_tokens - deep_row ||
      deep_words * sizeof(std::uint32_t) <
          SelectDeepScratchBytes(deep_tokens)) {
    return false;
  }
  // The layout only places pointers: SelectBlocks reads the row states and
  // the key magnitudes.
  const SelectDeepScratch layout =
      SelectDeepLayout(const_cast<std::uint32_t*>(deep), deep_tokens);
  SelectBlocks(q, blocks, mask, scores, n_tokens, start_pos, first_token,
               heads, dim, ratio, budget, mask_words, max_blocks, stream,
               live_blocks, layout.rows + deep_row, layout.key_max);
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
