// Flat forms of Qwen4-35B-A3B launchers whose signatures the Rust launcher
// contract cannot describe directly (docs/development/DESIGN.md,
// "launch.toml"): structs passed by value, correlated optional buffers, status
// codes and the quantized GEMM tier's routing hints. Each adapter forwards
// after checking what its launcher assumes; it belongs to the trusted base like
// the launchers themselves.

#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_KERNELS_ADAPTERS_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_KERNELS_ADAPTERS_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <iterator>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {

/// NarrowActivations to F16 rows (typed output).
void NarrowToHalf(const float* x, __half* out, std::size_t count,
                  hipStream_t stream);

/// SmallGemmC12 of a copy given as its rows and its escaped-block table of
/// `side_bytes` (a BF16 copy with `bf16`). False, launching nothing, for a
/// table under one block or a shape SmallGemmC12 does not take.
[[nodiscard]] bool SmallGemmC12Rows(const void* rows, const void* side,
                                    std::size_t side_bytes, bool bf16,
                                    const float* x, float* out,
                                    std::uint32_t n_tokens, std::uint32_t m,
                                    std::uint32_t k, hipStream_t stream);

/// PleConv with the rollback rows as a list: `snapshot_count` rows of
/// [(kernel - 1) * dilation][channels], none for a plain forward. False,
/// launching nothing, when the rows cannot hold every proper prefix.
[[nodiscard]] bool PleConvRows(const float* in, const float* w, float* history,
                               float* history_scratch, float* out,
                               float* const* snapshots,
                               std::uint32_t snapshot_count,
                               std::uint32_t n_tokens, std::uint32_t channels,
                               std::uint32_t kernel, std::uint32_t dilation,
                               hipStream_t stream);

/// GatedDeltaNet over 128-wide heads with the rollback rows split into the
/// first row (the full state, [v_heads][128][128], and the conv history,
/// [kernel - 1][channels]) and `rest` later rows of each list
/// (GdnRollbackRowFloats and [kernel - 1][channels]). Exactly one of `out`,
/// `out_q8` and `out_half` receives the rows; `out_rows` with `out` also
/// their Q8_1 rows (v_heads * 128 % 512 == 0). A nonzero
/// `out_half_stride` places the F16 rows that many elements apart. False,
/// launching nothing, when only one first row is given, rows come without a
/// first row, the rows cannot hold every proper prefix, or snapshots meet
/// `convolved`. Each of the first `checkpoints` (at most kMaxPassCheckpoints,
/// without rollback rows) in-pass checkpoints i (`checkpoint_state_i` with
/// `checkpoint_history_i`) receives the state and history after the first
/// `checkpoint_tokens_i` rows, ascending from 1 to n_tokens; the other slots
/// are null and zero.
[[nodiscard]] bool GatedDeltaNetRows(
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
    std::uint32_t checkpoints, hipEvent_t z_ready, hipStream_t stream);

/// DenseF16SsmGemm with the first `checkpoints` (at most
/// kMaxPassCheckpoints) in-pass checkpoint prefixes `checkpoint_tokens_i`,
/// ascending from 1 to n_tokens, the others zero. False, launching nothing,
/// for other checkpoint lists or when DenseF16SsmGemm declines.
[[nodiscard]] bool DenseF16SsmGemmRows(
    const void* w, const __half* x, const float* conv_w, const float* history,
    float* qkvz, float* convolved, std::uint32_t n_tokens, std::uint32_t m,
    std::uint32_t k, std::uint32_t channels, std::uint32_t kernel,
    std::uint32_t checkpoint_tokens_0, std::uint32_t checkpoint_tokens_1,
    std::uint32_t checkpoint_tokens_2, std::uint32_t checkpoint_tokens_3,
    std::uint32_t checkpoints, hipStream_t z_stream, hipEvent_t z_start,
    hipStream_t stream);

/// HcMixEpilogue that also writes `mixed` as the tier's Q8_1 rows; false,
/// launching nothing, unless they are unpadded (hidden % 512 == 0).
[[nodiscard]] bool HcMixEpilogueQ8_1(const float* xn, const float* gate,
                                     const float* inject_w, float* mixed,
                                     float* inject, void* rows,
                                     std::uint32_t n_tokens,
                                     std::uint32_t hidden,
                                     std::uint32_t streams, hipStream_t stream);

// The combines below take the steering term of the block output's write
// as its direction `steer_v`, `steer_coefficient` and `steer_ablate`
// (hip::SteeringTerm, Gufo #2070): the combine applies it to the row as it
// reads it, and a null direction leaves the row unsteered (the stock
// kernels).

/// HcCombine with its steering term.
void HcCombineSteered(float* res, const float* block_out, const float* inject,
                      std::uint32_t inject_parts, const float* gamma, float* xn,
                      std::uint32_t n_tokens, std::uint32_t hidden,
                      std::uint32_t streams, float eps, hipStream_t stream,
                      bool decode, const float* steer_v,
                      float steer_coefficient, bool steer_ablate);

/// HcCombineQ8_1; false, launching nothing, unless the norm's Q8_1 rows are
/// unpadded (streams * hidden % 512 == 0).
[[nodiscard]] bool HcCombineQ8_1Rows(
    float* res, const float* block_out, const float* inject,
    std::uint32_t inject_parts, const float* gamma, float* xn, void* xn_rows,
    std::uint32_t n_tokens, std::uint32_t hidden, std::uint32_t streams,
    float eps, const float* steer_v, float steer_coefficient, bool steer_ablate,
    hipStream_t stream);

/// HcCombineF16 without deferral.
void HcCombineF16Plain(float* res, const float* block_out, const float* inject,
                       std::uint32_t inject_parts, const float* gamma,
                       __half* xn, void* xn_q8, std::uint32_t n_tokens,
                       std::uint32_t hidden, std::uint32_t streams, float eps,
                       const float* steer_v, float steer_coefficient,
                       bool steer_ablate, hipStream_t stream);

/// HcCombineMoeF16 without a deferred update or inject partials; the
/// steering term is the MoE write's.
[[nodiscard]] bool HcCombineMoeF16Plain(
    float* res, const __half* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t n_tokens,
    std::uint32_t hidden, std::uint32_t streams, float eps, void* res16,
    bool res16_in, const float* steer_v, float steer_coefficient,
    bool steer_ablate, hipStream_t stream);

/// SiluScaleQ8_1 over `n` rows of `k`, each padded to the tier's width (its
/// padding blocks left as they are); false unless k % 32 == 0.
[[nodiscard]] bool SiluScaleQ8_1Rows(float* x, float scale, void* rows,
                                     std::uint32_t n, std::uint32_t k,
                                     hipStream_t stream);

/// SigmoidMulQ8_1 over `n` rows of `k`; false, launching nothing, unless
/// the rows are unpadded (k % 512 == 0).
[[nodiscard]] bool SigmoidMulQ8_1Rows(float* x, const float* g, void* rows,
                                      std::uint32_t n, std::uint32_t k,
                                      hipStream_t stream);

/// HcCombineF16 that defers its residual update into `defer_w` and, given
/// `inject_w`, replaces the `inject` logits it reads with the next mixer's
/// inject partials (every thread reads them before its first barrier).
/// False, launching nothing, unless four streams of at most 2,560 (a
/// multiple of 128) take the deferring kernel. A steered row is also stored
/// back over `block_out` for the combine that settles the update.
[[nodiscard]] bool HcCombineF16Deferred(
    float* res, float* block_out, float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t n_tokens,
    std::uint32_t hidden, std::uint32_t streams, float eps, float* defer_w,
    const float* inject_w, const void* res16, const float* steer_v,
    float steer_coefficient, bool steer_ablate, hipStream_t stream);

/// ExpandRes16 over `count` BF16 residual values (count % 4 == 0).
void ExpandRes16Rows(const void* src, float* dst, std::size_t count,
                     hipStream_t stream);

/// HcCombineMoeF16 that first applies a deferred combine's update
/// (`prior_out`, `prior_w`, read already steered) and, given `inject_w`,
/// replaces the `inject` logits it reads with the next mixer's inject
/// partials.
[[nodiscard]] bool HcCombineMoeF16Prior(
    float* res, const __half* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t n_tokens,
    std::uint32_t hidden, std::uint32_t streams, float eps,
    const float* prior_out, const float* prior_w, const float* inject_w,
    void* res16, bool res16_in, const float* steer_v, float steer_coefficient,
    bool steer_ablate, hipStream_t stream);

/// DenseF16Gemm over F16 rows `input_stride` elements apart.
[[nodiscard]] bool DenseF16GemmStrided(const void* w, const __half* x,
                                       float* out, std::size_t batch,
                                       std::size_t m, std::size_t k,
                                       std::size_t input_stride,
                                       hipStream_t stream);

/// GatedDeltaNetBatch over `count` requests given as lists: request i has
/// `n_tokens[i]` (1-8) rows, and with `state_rows[0][i]` its rollback rows
/// `state_rows[r][i]` and `conv_rows[r][i]` for every r < n_tokens[i] - 1
/// (row 0 the full state). A request with `ring[i]` chains its recurrent
/// state (GdnBatchItem::ring) with the words chain_start[i],
/// chain_rows[i] and chain_flush[i] (its history already in `conv_state`):
/// it brings no state rows, and its conv rows, if any, cover every proper
/// prefix. The descriptors go to `items_slot` (eight of 232 bytes): memory
/// the host addresses at its device address and that no queued work still
/// reads. Request i's output rows are `out`'s rows from `out_row[i]`
/// (`out_rows` in all); with `out_q8`, every output row's unpadded Q8_1 row
/// (quantize_q8_1's bytes) lands at the same row of it (Gufo #2018). With
/// `fused_state` (`count` zeroed blocks of GdnFusedStateBytes(), left zero
/// by every completed launch), the requests run in one launch with the same
/// bytes (Gufo #2035).
/// False, launching nothing, when a request brings rows without the full
/// state, or too few rows, or rows past `out_rows`.
[[nodiscard]] bool GatedDeltaNetBatchRows(
    void* items_slot, const float* const* qkv, std::uint32_t qkv_stride,
    const float* const* z, std::uint32_t z_stride,
    const float* const* alpha_beta, const float* conv_w, const float* a,
    const float* dt, const float* norm_w, float* const* conv_state,
    float* const* conv_scratch, float* const* qn, float* const* kn,
    float* const* raw, float* const* state, float* out, float* const* state_0,
    float* const* state_1, float* const* state_2, float* const* state_3,
    float* const* state_4, float* const* state_5, float* const* state_6,
    float* const* conv_0, float* const* conv_1, float* const* conv_2,
    float* const* conv_3, float* const* conv_4, float* const* conv_5,
    float* const* conv_6, float* const* ring, const std::uint32_t* chain_start,
    const std::uint32_t* chain_rows, const std::uint32_t* chain_flush,
    const std::uint32_t* n_tokens, std::uint32_t count, std::uint32_t k_heads,
    std::uint32_t v_heads, float eps, const std::uint32_t* out_row,
    std::uint32_t out_rows, void* out_q8, std::uint32_t* fused_state,
    hipStream_t stream);

/// RestoreGdnState from the first rollback row (the full state) and the
/// `rest` rows after it; false unless 1 <= keep <= rest + 1.
[[nodiscard]] bool RestoreGdnStateRows(
    float* state, const float* first, const float* const* rest,
    std::uint32_t rest_count, std::uint32_t keep, std::uint32_t k_heads,
    std::uint32_t v_heads, hipStream_t stream);

/// RestoreGdnLayers over `layers` linear layers given as lists: layer i's
/// state from its rollback rows state_r[i] (state_0 the full state) for
/// r < keep, its convolution history copied from conv_src[i]. False, with
/// nothing queued, when a row it reads is missing, there are too many
/// layers, an address is not 16-byte aligned or conv_elems is not a
/// multiple of four; the caller then restores the layers one by one.
[[nodiscard]] bool RestoreGdnLayersRows(
    float* const* state, float* const* conv_state, const float* const* conv_src,
    const float* const* state_0, const float* const* state_1,
    const float* const* state_2, const float* const* state_3,
    const float* const* state_4, const float* const* state_5,
    const float* const* state_6, std::uint32_t layers, std::uint32_t keep,
    std::uint32_t k_heads, std::uint32_t v_heads, std::uint32_t conv_elems,
    hipStream_t stream);

/// PrefetchRangesKernelLaunch over the first `a_bytes` of `a` and, when
/// given, the first `b_bytes` of `b` and `c_bytes` of `c`; a range of no bytes
/// is skipped. False, with nothing queued, unless every range is 16-byte
/// aligned.
[[nodiscard]] bool PrefetchRangesRows(const void* a, std::size_t a_bytes,
                                      const void* b, std::size_t b_bytes,
                                      const void* c, std::size_t c_bytes,
                                      std::uint32_t blocks, hipStream_t stream);

/// Argmax with its candidate scratch (n_tokens * kArgmaxParts candidates)
/// as untyped memory.
void ArgmaxFlat(const float* logits, void* scratch, std::int32_t* out,
                std::uint32_t n_tokens, std::uint32_t vocab,
                hipStream_t stream);

/// ArgmaxConfidence over the two words of `row` as unsigned: row[1] becomes
/// the float bits of softmax(logits)[row[0]].
void ArgmaxConfidenceFlat(const float* logits, std::uint32_t* row,
                          std::uint32_t vocab, hipStream_t stream);

/// PenalizedArgmax over (token, generated count, repeated) triples, row r
/// ending at end_r (row 0 starting at 0), with its partial and output
/// candidates in untyped memory; false unless 1 <= rows <= 7.
bool PenalizedArgmaxFlat(const float* logits, const std::uint32_t* penalties,
                         std::uint32_t end_0, std::uint32_t end_1,
                         std::uint32_t end_2, std::uint32_t end_3,
                         std::uint32_t end_4, std::uint32_t end_5,
                         std::uint32_t end_6, float repeat, float frequency,
                         float presence, void* partial, void* out,
                         std::uint32_t rows, std::uint32_t vocab,
                         hipStream_t stream);

/// GatherArgmaxCandidates writing `rows` candidates to untyped memory.
void GatherArgmaxCandidatesFlat(const float* logits, const std::uint32_t* ids,
                                void* out, std::uint32_t rows,
                                std::uint32_t vocab, hipStream_t stream);

/// VerificationCandidates over penalty rows as in PenalizedArgmaxFlat,
/// writing its 8-byte candidates to untyped memory; false unless
/// 1 <= rows <= 7, `mask_active` names only rows below `rows` and, with
/// `allowed_masks`, each row's `mask_stride` words cover the vocabulary.
bool VerificationCandidatesFlat(
    const float* logits, const std::uint32_t* penalties, std::uint32_t end_0,
    std::uint32_t end_1, std::uint32_t end_2, std::uint32_t end_3,
    std::uint32_t end_4, std::uint32_t end_5, std::uint32_t end_6,
    std::uint32_t* ids, std::uint32_t* scratch_ids, void* out,
    std::uint32_t rows, std::uint32_t vocab, const std::uint32_t* allowed_masks,
    std::uint32_t mask_stride, std::uint32_t mask_active, hipStream_t stream);

/// MtpTopCandidates with the scores packed behind the kMtpCandidates IDs in
/// `ids`, as the executor downloads them in one transfer.
void MtpTopCandidatesPacked(const float* logits, std::uint32_t* ids,
                            std::uint32_t* scratch_ids, std::uint32_t vocab,
                            hipStream_t stream);

// The quantized GEMM tier (mmq/qwen4exp_mmq.h). Its entry points return a
// status; these return whether they launched. Routed entry points take the
// caller's scratch (256-byte aligned, `scratch_bytes` long) for the tier's
// stack allocations, so each stream's work and every graph that captures it
// keeps its own; a call that needs more scratch aborts.

/// Resolves the decode kernels the first token would otherwise load (the
/// tier's and the wide W8A8 GEMM), launching nothing, as the C++ executor
/// does before serving.
[[nodiscard]] bool PrepareDecodeKernels(hipStream_t stream);

/// Frees the tier's scratch arena of `stream`, which is about to be
/// destroyed, after its queued work (as the C++ executor's destructor).
void MmqReleaseStream(hipStream_t stream);

/// Q8_1 activations of `n` rows of `k` floats for the decode GEMVs.
[[nodiscard]] bool MmqQuantizeQ8_1(const float* x, void* x_q8, std::uint32_t n,
                                   std::uint32_t k, hipStream_t stream);

/// Q8_0 matrix-vector products over pre-quantized rows; the gated form
/// writes (up . x) * silu(gate . x).
[[nodiscard]] bool MmqQ8DenseVec(const void* w, const void* x_q8, float* out,
                                 std::uint32_t m, std::uint32_t n,
                                 std::uint32_t k, hipStream_t stream);
[[nodiscard]] bool MmqQ8GatedDenseVec(const void* up, const void* gate,
                                      const void* x_q8, float* out,
                                      std::uint32_t m, std::uint32_t n,
                                      std::uint32_t k, hipStream_t stream);

/// Q4_K matrix-vector products (the MTP draft head) over 1-8 pre-quantized
/// rows.
[[nodiscard]] bool MmqQ4KDenseVec(const void* w, const void* x_q8, float* out,
                                  std::uint32_t m, std::uint32_t n,
                                  std::uint32_t k, hipStream_t stream);

/// Q6_K matrix-vector products (an output head kept in its GGUF format)
/// over 1-8 pre-quantized rows, one wave per weight row.
[[nodiscard]] bool MmqQ6KDenseVec(const void* w, const void* x_q8, float* out,
                                  std::uint32_t m, std::uint32_t n,
                                  std::uint32_t k, hipStream_t stream);

/// The Q6_K output head on int8 WMMA over 1-32 pre-quantized rows
/// (qwen4exp_mmq_q6_K_head_wmma_preq).
[[nodiscard]] bool MmqQ6KHead(const void* w, const void* x_q8, float* out,
                              std::uint32_t m, std::uint32_t n, std::uint32_t k,
                              hipStream_t stream);

/// Routed vector projections (one or two weight sets) and the gated form.
[[nodiscard]] bool MmqMoeVec(WeightType type, const void* w, const float* x,
                             const std::int32_t* ids, float* out,
                             std::uint32_t m, std::uint32_t k,
                             std::uint32_t n_tokens, std::uint32_t n_experts,
                             std::uint32_t n_used, void* scratch,
                             std::size_t scratch_bytes, hipStream_t stream);
[[nodiscard]] bool MmqMoeVecPair(WeightType type, const void* w_a,
                                 const void* w_b, const float* x,
                                 const std::int32_t* ids, float* out_a,
                                 float* out_b, std::uint32_t m, std::uint32_t k,
                                 std::uint32_t n_tokens,
                                 std::uint32_t n_experts, std::uint32_t n_used,
                                 void* scratch, std::size_t scratch_bytes,
                                 hipStream_t stream);
[[nodiscard]] bool MmqMoeGatedVec(
    WeightType type, const void* gate, const void* up, const float* x,
    const std::int32_t* ids, float* out, std::uint32_t m, std::uint32_t k,
    std::uint32_t n_tokens, std::uint32_t n_experts, std::uint32_t n_used,
    void* scratch, std::size_t scratch_bytes, hipStream_t stream);
[[nodiscard]] bool MmqQ8MoeGatedVec(
    WeightType type, const void* gate, const void* up, const void* x_q8,
    const std::int32_t* ids, float* out, std::uint32_t m, std::uint32_t k,
    std::uint32_t n_tokens, std::uint32_t n_experts, std::uint32_t n_used,
    void* scratch, std::size_t scratch_bytes, hipStream_t stream);
/// One token's routed gate/up with SwiGLU (MmqQ8MoeGatedVec, into
/// `gate_out`) and down projection over those rows (`down_out`) in two
/// launches, the gated one also quantizing the down input
/// (qwen4exp_mmq_moe_gated_down_vec, Gufo #1712). `counters` holds
/// n_used * m / 32 zeroed words and is left zero.
[[nodiscard]] bool MmqMoeGatedDownVec(
    WeightType gate_type, const void* gate, const void* up, const void* x_q8,
    const std::int32_t* ids, float* gate_out, WeightType down_type,
    const void* down, float* down_out, std::uint32_t m, std::uint32_t k,
    std::uint32_t n_experts, std::uint32_t n_used, std::uint32_t* counters,
    void* scratch, std::size_t scratch_bytes, hipStream_t stream);

/// Tiled routed projections with the column-grid hints the executor derives
/// from the expert counts (`max_rows` 0 and `tile_cols` 0: no hint).
[[nodiscard]] bool MmqMoeTiled(WeightType type, const void* w, const float* x,
                               const std::int32_t* ids, float* out,
                               std::uint32_t m, std::uint32_t k,
                               std::uint32_t n_tokens, std::uint32_t n_experts,
                               std::uint32_t n_used, std::uint32_t max_rows,
                               std::uint32_t tile_cols, void* scratch,
                               std::size_t scratch_bytes, hipStream_t stream);
[[nodiscard]] bool MmqQ4KMoePairTiled(
    const void* w_a, const void* w_b, const float* x, const std::int32_t* ids,
    float* out_a, float* out_b, std::uint32_t m, std::uint32_t k,
    std::uint32_t n_tokens, std::uint32_t n_experts, std::uint32_t n_used,
    std::uint32_t max_rows, std::uint32_t tile_cols, void* scratch,
    std::size_t scratch_bytes, hipStream_t stream);

/// The rope launches with their static YaRN constants as scalars
/// (`YarnRope`: enabled, low, high, inv_factor, mscale); disabled keeps the
/// original instruction sequence.
bool AttentionF16GemmYarn(
    const void* weights, const __half* input, const float* q_gamma,
    const float* k_gamma, float* query, float* gate, __half* keys,
    __half* values, std::uint32_t n_tokens, const std::uint32_t* position,
    float theta, float eps, std::uint32_t heads, std::uint32_t hidden,
    hipStream_t stream, const qwen::vision::DeviceRope* rope,
    std::uint32_t yarn_enabled, float yarn_low, float yarn_high,
    float yarn_inv_factor, float yarn_mscale);
bool PrepareAttentionYarn(
    const float* packed, std::uint32_t stride, const float* q_gamma,
    const float* k_gamma, float* q, float* gate, __half* k_cache,
    __half* v_cache, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t d, std::uint32_t rotary_dim,
    const std::uint32_t* start_pos, float theta, float eps, hipStream_t stream,
    const qwen::vision::DeviceRope* rope, bool prefill,
    std::uint32_t yarn_enabled, float yarn_low, float yarn_high,
    float yarn_inv_factor, float yarn_mscale);
void RopeYarn(float* x, std::uint32_t n_tokens, std::uint32_t heads,
              std::uint32_t d, std::uint32_t rotary_dim,
              const std::uint32_t* start_pos, float theta, hipStream_t stream,
              const qwen::vision::DeviceRope* rope, std::uint32_t yarn_enabled,
              float yarn_low, float yarn_high, float yarn_inv_factor,
              float yarn_mscale);
void PoolIndexerBlocksYarn(
    const float* raw_keys, const float* gamma, __half* blocks,
    const std::uint32_t* first_block, const std::uint32_t* start_pos,
    std::uint32_t n_tokens, std::uint32_t grid_blocks, std::uint32_t ratio,
    std::uint32_t dim, std::uint32_t rotary_dim, float theta, float eps,
    std::uint32_t capacity, hipStream_t stream,
    const qwen::vision::DeviceRope* rope, std::uint32_t yarn_enabled,
    float yarn_low, float yarn_high, float yarn_inv_factor, float yarn_mscale);

/// RerotateKeys with both scalings flattened (`YarnRope`: enabled, low, high,
/// inv_factor, mscale).
void RerotateKeysYarn(const __half* source, __half* destination,
                      std::uint32_t first_row, std::uint32_t n_rows,
                      std::uint32_t heads, std::uint32_t head_dim,
                      std::uint32_t rotary, std::uint32_t pos_stride,
                      float theta, const qwen::vision::DeviceRope* rope,
                      std::uint32_t from_enabled, float from_low,
                      float from_high, float from_inv_factor, float from_mscale,
                      std::uint32_t to_enabled, float to_low, float to_high,
                      float to_inv_factor, float to_mscale, hipStream_t stream);

// --- Gufo #1459: fused decode launches and the sketched draft head ---------

/// Pointers of the rollback table gated_delta_net_fused_pending writes: the
/// state rows' RollbackRows, then kGdnChainSlots history pointers (the
/// history rows' RollbackRows and more), so that every chain word `conv` up
/// to kGdnChainSlots names a history row.
inline constexpr std::size_t kGdnPendingTableWords =
    std::size(RollbackRows{}.rows) + kGdnChainSlots;

/// GatedDeltaNet's fused decode route (GdnDecodeFusedKernel) over 128-wide
/// heads and four convolution taps, with its zeroed counters in
/// `fused_state` (`fused_state_words` words) and F32 rows in `out`
/// (`out_rows` also their Q8_1 rows). Rollback row r is `state_r` with
/// `conv_r`; the first `snapshot_rows` (0, or at least n_tokens - 1) receive
/// this pass's rows, and all given rows, a prefix, back a pending rollback
/// (`keep`, with `table`) or a chained state (`chain` and `ring`). With
/// `ab_w`, the alpha/beta projection (SmallGemm over `ab_x`) is written to
/// `alpha_beta` first, inside the launch where it can. With `keep`, before
/// launching it writes `table` from the host: kGdnPendingTableWords
/// pointers, the history pointers past the given rows repeating the last
/// one (`conv_state` without rows); `chain` is read only with `ring`. False,
/// launching nothing, when the fused route does not cover the pass (1-8
/// rows, channels a multiple of 256, at most 64 value heads), the counters
/// are smaller than GdnFusedStateBytes(), the rows are no prefix, too few
/// for the snapshots or, with `keep`, fewer than `pending_rows`.
[[nodiscard]] bool GatedDeltaNetFusedRows(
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
    hipStream_t stream);

/// ApplyGdnChains over `layers` linear layers given as lists. False,
/// launching nothing, for more than GdnChainLayers::kMax layers.
[[nodiscard]] bool ApplyGdnChainsRows(float* const* state,
                                      const float* const* ring,
                                      std::uint32_t layers, std::uint32_t start,
                                      std::uint32_t rows, std::uint32_t k_heads,
                                      std::uint32_t v_heads,
                                      hipStream_t stream);

/// RouterFused with its zeroed counters in `state` (`state_words` words).
/// False, launching nothing, when they are smaller than
/// RouterFusedStateBytes() or RouterFused declines the shape.
[[nodiscard]] bool RouterFusedRows(const void* w, WeightType type,
                                   const float* x, float* logits,
                                   std::int32_t* ids, float* weights,
                                   std::uint32_t n_tokens, std::uint32_t m,
                                   std::uint32_t k, std::uint32_t n_experts,
                                   std::uint32_t top_k, std::uint32_t* state,
                                   std::size_t state_words, hipStream_t stream);

/// IndexerDecodeFused over flat operands with its zeroed counters in
/// `state` (`state_words` words). False, launching nothing, when they are
/// smaller than IndexerFusedStateBytes() or IndexerDecodeFused declines.
[[nodiscard]] bool IndexerDecodeFusedRows(
    const void* wk, const void* wq, WeightType type, const float* x,
    std::uint32_t k, float* ik, float* iq, float* ring, const float* q_gamma,
    const float* k_gamma, __half* blocks, const std::uint32_t* first_block,
    const std::uint32_t* start_pos, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t dim, std::uint32_t ratio, std::uint32_t rotary_dim,
    float theta, float eps, std::uint32_t capacity, std::uint32_t pool_blocks,
    const qwen::vision::DeviceRope* rope, std::uint32_t yarn_enabled,
    float yarn_low, float yarn_high, float yarn_inv_factor, float yarn_mscale,
    std::uint32_t* state, std::size_t state_words, hipStream_t stream);

/// SketchQ4K of `rows` Q4_K rows of `cols` weights; false, launching
/// nothing, unless cols is a multiple of 256 of at most 256 groups.
[[nodiscard]] bool SketchQ4KRows(const void* q4k, void* codes, void* scales,
                                 float* row_scales, std::uint32_t rows,
                                 std::uint32_t cols, hipStream_t stream);

/// qwen4exp_mmq_q4_K_sketch_vec_preq: false, launching nothing, when the tier
/// declines (k a multiple of 256 up to 3072).
[[nodiscard]] bool MmqQ4KSketchVec(const void* codes, const void* scales,
                                   const float* row_scales, const void* w,
                                   const void* x_q8, float* out,
                                   std::uint32_t* counters, std::uint32_t m,
                                   std::uint32_t k, float margin,
                                   hipStream_t stream);

/// qwen4exp_mmq_q4_K_sketch_rows_preq (Gufo #2088): false, launching
/// nothing, unless k is 2048 and the sketch keeps ten counter words.
[[nodiscard]] bool MmqQ4KSketchRows(const void* codes, const void* scales,
                                    const float* row_scales, const void* w,
                                    const void* rows_q8, float* out,
                                    std::uint32_t* counters, std::uint32_t m,
                                    std::uint32_t n, std::uint32_t k,
                                    std::uint32_t out_stride, float margin,
                                    hipStream_t stream);

// --- Gufo #2018: a decode batch's router and routed experts ---------------

/// RouterBatch with its counters (`state_words` zeroed words, at least
/// RouterBatchStateBytes()): false, launching nothing, for other shapes.
[[nodiscard]] bool RouterBatchRows(
    const void* w, WeightType type, const float* x, float* logits,
    std::int32_t* ids, float* weights, std::uint32_t n_tokens, std::uint32_t m,
    std::uint32_t k, std::uint32_t n_experts, std::uint32_t top_k,
    std::uint32_t* state, std::size_t state_words, std::int32_t* groups,
    std::int32_t* order, hipStream_t stream);

/// qwen4exp_mmq_moe_gated_vec_routed over the caller's scratch (`x_q8`
/// optional): false, launching nothing, when the tier declines.
[[nodiscard]] bool MmqMoeGatedVecRouted(
    WeightType type, const void* gate, const void* up, const float* x,
    const void* x_q8, const std::int32_t* ids, std::int32_t* groups, float* out,
    std::uint32_t m, std::uint32_t k, std::uint32_t n_tokens,
    std::uint32_t n_experts, std::uint32_t n_used, void* scratch,
    std::size_t scratch_bytes, hipStream_t stream);

/// qwen4exp_mmq_moe_down_vec_routed over the caller's scratch.
[[nodiscard]] bool MmqMoeDownVecRouted(
    WeightType type, const void* w, const float* x, const std::int32_t* ids,
    std::int32_t* order, float* out, std::uint32_t m, std::uint32_t k,
    std::uint32_t slots, std::uint32_t n_experts, void* scratch,
    std::size_t scratch_bytes, hipStream_t stream);

/// A decode batch's attention for one layer in one launch per kernel (Gufo
/// #2018, #2035, the executor's BatchAttention): the batch's tables
/// (AttentionBatchTable: `rows` rows, then the `count` sessions' caches)
/// written into `table_slot`, then PrepareAttentionBatch, the indexer key
/// projection and StoreRowsBatch, without `sparse` PoolIndexerBlocksBatch,
/// with it the indexer query, RopeBatch, PoolIndexerBlocksBatch and
/// SelectBlocksBatch, then AttentionBatch (a dense sweep without `sparse`)
/// and the output gate.
/// False, launching nothing, unless every session's rows add up to `rows`
/// (1-64, up to 8 sessions) and the geometry is the batched kernels'
/// (256-wide heads, four indexer heads of 128, ratio 4, unquantized
/// indexer projections whose K is a multiple of 512).
[[nodiscard]] bool AttentionBatchRows(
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
    bool sparse, hipStream_t stream);

// --- Gufo #2250: prompt selection at depth ---------------------------------

/// SelectBlocksDeep with its scratch as `scratch_words` words, laid out by
/// SelectDeepLayout for n_tokens rows. False, launching nothing, when they
/// hold fewer than SelectDeepScratchBytes(n_tokens) bytes.
[[nodiscard]] bool SelectBlocksDeepScratch(
    const float* q, const __half* blocks, std::uint32_t* mask,
    std::uint32_t* scratch, std::size_t scratch_words, std::uint32_t n_tokens,
    const std::uint32_t* start_pos, std::uint32_t first_token,
    std::uint32_t ratio, std::uint32_t budget, std::uint32_t mask_words,
    std::uint32_t max_blocks, std::uint32_t live_blocks, hipStream_t stream);

/// SelectBlocks of n_tokens queries that a SelectBlocksDeep launch over
/// `deep_tokens` rows took as its rows deep_row onward, with that launch's
/// row states and key magnitudes from its scratch `deep` (`deep_words`
/// words). False, launching nothing, when the rows lie past deep_tokens or
/// the scratch holds fewer than SelectDeepScratchBytes(deep_tokens) bytes.
[[nodiscard]] bool SelectBlocksDeepRows(
    const float* q, const __half* blocks, std::uint32_t* mask, float* scores,
    std::uint32_t n_tokens, const std::uint32_t* start_pos,
    std::uint32_t first_token, std::uint32_t heads, std::uint32_t dim,
    std::uint32_t ratio, std::uint32_t budget, std::uint32_t mask_words,
    std::uint32_t max_blocks, std::uint32_t live_blocks,
    const std::uint32_t* deep, std::size_t deep_words,
    std::uint32_t deep_tokens, std::uint32_t deep_row, hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_KERNELS_ADAPTERS_HPP_
