#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#include "src/runtime/lora/kernels/adapters.hpp"
#include "src/runtime/lora/low_rank.hpp"
#include "src/runtime/lora/steering_kernels.hpp"

namespace gufo::hip {
namespace {

bool Aligned(const void* p, std::size_t bytes) {
  return reinterpret_cast<std::uintptr_t>(p) % bytes == 0;
}

/// The factor pair of one side, with the row alignment LaunchLowRankAdd
/// requires of A (16 bytes as float32, 8 as half; B needs none).
LowRankFactor Factor(const __half* half, const float* single,
                     std::size_t half_alignment, std::size_t single_alignment) {
  if ((half == nullptr) == (single == nullptr))
    throw std::invalid_argument(
        "a low-rank factor needs exactly one of half and float32 storage");
  if ((half && !Aligned(half, half_alignment)) ||
      (single && !Aligned(single, single_alignment)))
    throw std::invalid_argument("a low-rank factor is not aligned");
  return {.half = half, .single = single};
}

std::span<float> Scratch(float* scratch, std::uint32_t rows,
                         std::uint32_t rank) {
  if (scratch == nullptr)
    return {};
  return {scratch, std::size_t{rows} * rank};
}

LowRankRegime Regime(bool matrix) {
  return matrix ? LowRankRegime::Matrix : LowRankRegime::SmallRows;
}

}  // namespace

void LaunchLowRankAddFlat(const float* x, const __half* a_half,
                          const float* a_single, const __half* b_half,
                          const float* b_single, float multiplier, float* y,
                          std::uint32_t rows, std::uint32_t inputs,
                          std::uint32_t outputs, std::uint32_t rank,
                          bool matrix, float* scratch,
                          std::uint32_t tile_threads, std::uint32_t pitch,
                          hipStream_t stream) {
  if (!Aligned(x, 16))
    throw std::invalid_argument("low-rank input rows are not 16-byte aligned");
  LaunchLowRankAdd(x, Factor(a_half, a_single, 8, 16),
                   Factor(b_half, b_single, 1, 1), multiplier, y, rows, inputs,
                   outputs, rank, Regime(matrix), Scratch(scratch, rows, rank),
                   stream, tile_threads, pitch);
}

void LaunchLowRankAddFp16Flat(const __half* x, const __half* a_half,
                              const float* a_single, const __half* b_half,
                              const float* b_single, float multiplier, float* y,
                              std::uint32_t rows, std::uint32_t inputs,
                              std::uint32_t outputs, std::uint32_t rank,
                              bool matrix, float* scratch,
                              std::uint32_t tile_threads, std::uint32_t pitch,
                              hipStream_t stream) {
  if (!Aligned(x, 8))
    throw std::invalid_argument(
        "low-rank half input rows are not 8-byte aligned");
  LaunchLowRankAddFp16(
      x, Factor(a_half, a_single, 8, 16), Factor(b_half, b_single, 1, 1),
      multiplier, y, rows, inputs, outputs, rank, Regime(matrix),
      Scratch(scratch, rows, rank), stream, tile_threads, pitch);
}

void LaunchIndexedLowRankAddFlat(const float* x, const __half* a_half,
                                 const float* a_single, const __half* b_half,
                                 const float* b_single, float multiplier,
                                 float* y, std::uint32_t rows,
                                 std::uint32_t inputs, std::uint32_t outputs,
                                 std::uint32_t rank,
                                 const std::int32_t* experts,
                                 const float* weights, hipStream_t stream) {
  if (!Aligned(x, 16))
    throw std::invalid_argument("low-rank input rows are not 16-byte aligned");
  LaunchIndexedLowRankAdd(
      x, Factor(a_half, a_single, 8, 16), Factor(b_half, b_single, 1, 1),
      multiplier, y, rows, inputs, outputs, rank,
      {.experts = experts, .weights = weights, .compact_to_pair = nullptr},
      stream);
}

void LaunchIndexedLowRankAddFp16Flat(
    const __half* x, const __half* a_half, const float* a_single,
    const __half* b_half, const float* b_single, float multiplier, __half* y,
    std::uint32_t rows, std::uint32_t inputs, std::uint32_t outputs,
    std::uint32_t rank, const std::int32_t* experts, const float* weights,
    bool matrix, const std::int32_t* offsets, const std::int32_t* slots,
    std::uint32_t stack, hipStream_t stream) {
  if (!Aligned(x, 8))
    throw std::invalid_argument(
        "low-rank half input rows are not 8-byte aligned");
  LaunchIndexedLowRankAddFp16(
      x, Factor(a_half, a_single, 8, 16), Factor(b_half, b_single, 1, 1),
      multiplier, y, rows, inputs, outputs, rank,
      {.experts = experts,
       .weights = weights,
       .compact_to_pair = nullptr,
       .regime = Regime(matrix),
       .runs = {.offsets = offsets, .experts = stack, .slots = slots}},
      stream);
}

namespace {
// Inkling 2's route layout (flat::MoeRoute in
// src/models/inkling2/kernels/adapters.hip): 128 expert counts, 129 group
// offsets, 128 fill counters, the item count, three item lists of
// ceil(p / tile) + 128 entries, then the sorted tokens and the pair map of p
// entries each.
constexpr std::uint32_t kRouteExperts = 128;
}  // namespace

void LaunchIndexedLowRankAddFp16RouteFlat(
    const __half* x, const __half* a_half, const float* a_single,
    const __half* b_half, const float* b_single, float multiplier, __half* y,
    std::uint32_t p, std::uint32_t inputs, std::uint32_t outputs,
    std::uint32_t rank, const std::int32_t* experts, bool matrix,
    const std::int32_t* route, std::uint32_t tile, std::uint32_t stack,
    hipStream_t stream) {
  if ((tile != 32 && tile != 64 && tile != 128 && tile != 256) || p == 0 ||
      p % 8 != 0 || stack == 0 || stack > kRouteExperts)
    throw std::invalid_argument("not an Inkling 2 MoE route geometry");
  if (!Aligned(x, 8))
    throw std::invalid_argument(
        "low-rank half input rows are not 8-byte aligned");
  const std::size_t items = (std::size_t{p} + tile - 1) / tile + kRouteExperts;
  const std::int32_t* offsets = route + kRouteExperts;
  const std::int32_t* pair = route + 386 + 3 * items + p;
  LaunchIndexedLowRankAddFp16(
      x, Factor(a_half, a_single, 8, 16), Factor(b_half, b_single, 1, 1),
      multiplier, y, p, inputs, outputs, rank,
      {.experts = experts,
       .weights = nullptr,
       .compact_to_pair = pair,
       .regime = Regime(matrix),
       .runs = {.offsets = offsets, .experts = stack, .slots = nullptr}},
      stream);
}

void LaunchEmbeddingLowRankAddFlat(const std::int32_t* ids,
                                   const __half* a_half, const float* a_single,
                                   const __half* b_half, const float* b_single,
                                   float multiplier, float* y,
                                   std::uint32_t rows, std::uint32_t outputs,
                                   std::uint32_t rank, hipStream_t stream) {
  LaunchEmbeddingLowRankAdd(ids, Factor(a_half, a_single, 1, 1),
                            Factor(b_half, b_single, 1, 1), multiplier, y, rows,
                            outputs, rank, stream);
}

void LaunchSteerFlat(float* y, const float* v, float coefficient, bool ablate,
                     std::uint32_t count, std::uint32_t width,
                     std::size_t stride, hipStream_t stream) {
  LaunchSteer(y, {count, width, stride}, v, coefficient, ablate, stream);
}

void LaunchSteerFp16Flat(__half* y, const float* v, float coefficient,
                         bool ablate, std::uint32_t count, std::uint32_t width,
                         std::size_t stride, hipStream_t stream) {
  LaunchSteerFp16(y, {count, width, stride}, v, coefficient, ablate, stream);
}

void LaunchSteerResidualAddFlat(const float* residual, const float* update,
                                float* out, const float* v, float coefficient,
                                bool ablate, std::uint32_t count,
                                std::uint32_t width, std::size_t stride,
                                hipStream_t stream) {
  LaunchSteerResidualAdd(residual, update, out, {count, width, stride},
                         {v, coefficient, ablate}, stream);
}

void LaunchSteerRoutedFlat(float* y, const float* v, float coefficient,
                           bool ablate, std::uint32_t count,
                           std::uint32_t width, std::size_t stride,
                           const std::int32_t* experts, hipStream_t stream) {
  LaunchSteer(y, {count, width, stride, experts}, v, coefficient, ablate,
              stream);
}

void LaunchSteerRoutedFp16Flat(__half* y, const float* v, float coefficient,
                               bool ablate, std::uint32_t count,
                               std::uint32_t width, std::size_t stride,
                               const std::int32_t* experts,
                               hipStream_t stream) {
  LaunchSteerFp16(y, {count, width, stride, experts}, v, coefficient, ablate,
                  stream);
}

void LaunchSteerRowScalesFlat(const float* x, std::uint32_t nsum,
                              std::uint32_t rows, std::uint32_t width,
                              const float* v, float coefficient, bool ablate,
                              float* scales, hipStream_t stream) {
  LaunchSteerRowScales(x, nsum, rows, width, {v, coefficient, ablate}, scales,
                       stream);
}

void LaunchSteerPairScalesFlat(const __half* pairs, const float* weights,
                               std::uint32_t slots, std::uint32_t tokens,
                               std::uint32_t width, const float* v,
                               float coefficient, bool ablate, float* scales,
                               hipStream_t stream) {
  LaunchSteerPairScales(pairs, weights, slots, tokens, width,
                        {v, coefficient, ablate}, scales, stream);
}

}  // namespace gufo::hip
