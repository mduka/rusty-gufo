// Flat forms of the low-rank and steering launchers whose signatures the Rust
// launcher contract cannot describe directly (docs/development/DESIGN.md,
// "launch.toml"): factor and row structs, spans and enum regimes. Each adapter
// forwards after checking what its launcher assumes; it belongs to the
// trusted base like the launchers themselves.

#ifndef GUFO_RUNTIME_LORA_KERNELS_ADAPTERS_HPP_
#define GUFO_RUNTIME_LORA_KERNELS_ADAPTERS_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::hip {

/// LaunchLowRankAdd with each factor as a half and a float32 pointer, exactly
/// one of them set; the regime as `matrix` (LowRankRegime::Matrix when true,
/// else SmallRows); `scratch` of rows * rank floats or null; `tile_threads` and
/// `pitch` as tile_threads and y_pitch. Throws std::invalid_argument, launching
/// nothing, for factors other than one of each pair, `x` rows not 16-byte
/// aligned, or `a` rows not aligned to 16 bytes as float32 or 8 bytes as half.
void LaunchLowRankAddFlat(const float* x, const __half* a_half,
                          const float* a_single, const __half* b_half,
                          const float* b_single, float multiplier, float* y,
                          std::uint32_t rows, std::uint32_t inputs,
                          std::uint32_t outputs, std::uint32_t rank,
                          bool matrix, float* scratch,
                          std::uint32_t tile_threads, std::uint32_t pitch,
                          hipStream_t stream);

/// LaunchLowRankAddFp16 as LaunchLowRankAddFlat, with IEEE half `x` (rows
/// 8-byte aligned).
void LaunchLowRankAddFp16Flat(const __half* x, const __half* a_half,
                              const float* a_single, const __half* b_half,
                              const float* b_single, float multiplier, float* y,
                              std::uint32_t rows, std::uint32_t inputs,
                              std::uint32_t outputs, std::uint32_t rank,
                              bool matrix, float* scratch,
                              std::uint32_t tile_threads, std::uint32_t pitch,
                              hipStream_t stream);

/// LaunchIndexedLowRankAdd on F32 rows in their own order, without a row
/// map or expert runs: row r of `x` updates row r of `y` with the factors of
/// expert experts[r] (a negative ID keeps the row), times weights[r] when
/// `weights` is set. Throws std::invalid_argument, launching nothing, for
/// factors other than one of each pair, `x` rows not 16-byte aligned, or `a`
/// rows not aligned to 16 bytes as float32 or 8 bytes as half.
void LaunchIndexedLowRankAddFlat(const float* x, const __half* a_half,
                                 const float* a_single, const __half* b_half,
                                 const float* b_single, float multiplier,
                                 float* y, std::uint32_t rows,
                                 std::uint32_t inputs, std::uint32_t outputs,
                                 std::uint32_t rank,
                                 const std::int32_t* experts,
                                 const float* weights, hipStream_t stream);

/// LaunchIndexedLowRankAddFp16 on IEEE half rows in pair order (rows 8-byte
/// aligned), with `stack` expert runs (LowRankRuns with `slots`, which map
/// each run entry to its pair or to -1); the regime as `matrix`. Throws
/// std::invalid_argument, launching nothing, as LaunchIndexedLowRankAddFlat.
void LaunchIndexedLowRankAddFp16Flat(
    const __half* x, const __half* a_half, const float* a_single,
    const __half* b_half, const float* b_single, float multiplier, __half* y,
    std::uint32_t rows, std::uint32_t inputs, std::uint32_t outputs,
    std::uint32_t rank, const std::int32_t* experts, const float* weights,
    bool matrix, const std::int32_t* offsets, const std::int32_t* slots,
    std::uint32_t stack, hipStream_t stream);

/// LaunchIndexedLowRankAddFp16 over an Inkling 2 MoE route: `x` holds the `p`
/// pair rows in the route's expert-sorted order, `route` the words Inkling's
/// flat::MoeRoute wrote for these IDs and `tile` (fast::MoeWs: the group
/// offsets at word 128 are the runs of the first `stack` experts, the pair
/// map after the item lists and the sorted tokens names each sorted row's
/// pair, its row of `y`). Throws std::invalid_argument, launching nothing,
/// for a geometry MoeRoute refuses and as LaunchIndexedLowRankAddFlat.
void LaunchIndexedLowRankAddFp16RouteFlat(
    const __half* x, const __half* a_half, const float* a_single,
    const __half* b_half, const float* b_single, float multiplier, __half* y,
    std::uint32_t p, std::uint32_t inputs, std::uint32_t outputs,
    std::uint32_t rank, const std::int32_t* experts, bool matrix,
    const std::int32_t* route, std::uint32_t tile, std::uint32_t stack,
    hipStream_t stream);

/// LaunchEmbeddingLowRankAdd with each factor as a half and a float32
/// pointer, exactly one of them set (no alignment needed).
void LaunchEmbeddingLowRankAddFlat(const std::int32_t* ids,
                                   const __half* a_half, const float* a_single,
                                   const __half* b_half, const float* b_single,
                                   float multiplier, float* y,
                                   std::uint32_t rows, std::uint32_t outputs,
                                   std::uint32_t rank, hipStream_t stream);

/// LaunchSteer on `count` rows of `width` floats, `stride` apart, with no
/// routed experts.
void LaunchSteerFlat(float* y, const float* v, float coefficient, bool ablate,
                     std::uint32_t count, std::uint32_t width,
                     std::size_t stride, hipStream_t stream);

/// LaunchSteerFp16 as LaunchSteerFlat, on IEEE half rows.
void LaunchSteerFp16Flat(__half* y, const float* v, float coefficient,
                         bool ablate, std::uint32_t count, std::uint32_t width,
                         std::size_t stride, hipStream_t stream);

/// LaunchSteerResidualAdd with the rows and the term as scalars.
void LaunchSteerResidualAddFlat(const float* residual, const float* update,
                                float* out, const float* v, float coefficient,
                                bool ablate, std::uint32_t count,
                                std::uint32_t width, std::size_t stride,
                                hipStream_t stream);

/// LaunchSteer on routed rows: row r keeps its values when experts[r] is
/// negative (an inactive slot).
void LaunchSteerRoutedFlat(float* y, const float* v, float coefficient,
                           bool ablate, std::uint32_t count,
                           std::uint32_t width, std::size_t stride,
                           const std::int32_t* experts, hipStream_t stream);

/// LaunchSteerFp16 on routed rows, as LaunchSteerRoutedFlat.
void LaunchSteerRoutedFp16Flat(__half* y, const float* v, float coefficient,
                               bool ablate, std::uint32_t count,
                               std::uint32_t width, std::size_t stride,
                               const std::int32_t* experts, hipStream_t stream);

/// LaunchSteerRowScales with the term as scalars.
void LaunchSteerRowScalesFlat(const float* x, std::uint32_t nsum,
                              std::uint32_t rows, std::uint32_t width,
                              const float* v, float coefficient, bool ablate,
                              float* scales, hipStream_t stream);

/// LaunchSteerPairScales on IEEE half pair rows, with the term as scalars.
void LaunchSteerPairScalesFlat(const __half* pairs, const float* weights,
                               std::uint32_t slots, std::uint32_t tokens,
                               std::uint32_t width, const float* v,
                               float coefficient, bool ablate, float* scales,
                               hipStream_t stream);

}  // namespace gufo::hip

#endif  // GUFO_RUNTIME_LORA_KERNELS_ADAPTERS_HPP_
