// Flat launchers of the MiniMax H3 vision tower's kernels: the 10 kernels of
// Gufo v0.40.0's src/models/minimax_h3/vision_tower.hip, which its host code
// (EncodeOneVision) launches inline. Each launcher launches one kernel with
// the grid, block size and arguments of Gufo's host code; the Rust host
// code calls them in Gufo's order. Fixes belong to the vision work package
// (WP2).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::minimax_h3::flat::vision {

/// Bf16ToFloatKernel over `n` values: Grid(n) blocks of 256.
void LaunchBf16ToFloat(const std::uint16_t* input, float* output, std::size_t n,
                       hipStream_t stream);

/// BiasKernel over `rows` rows of `cols` values (the linear epilogue):
/// Grid(rows * cols) blocks of 256.
void LaunchBias(const float* input, const std::uint16_t* bias,
                std::uint16_t* output, std::uint32_t rows, std::uint32_t cols,
                hipStream_t stream);

/// LayerNormKernel: one block of 256 per row of `cols` values.
void LaunchLayerNorm(const std::uint16_t* input, std::uint16_t* output,
                     const std::uint16_t* weight, const std::uint16_t* bias,
                     std::uint32_t rows, std::uint32_t cols,
                     hipStream_t stream);

/// AddKernel over `n` values: Grid(n) blocks of 256.
void LaunchAdd(const std::uint16_t* left, const std::uint16_t* right,
               std::uint16_t* output, std::size_t n, hipStream_t stream);

/// GeluKernel over `n` values in place: Grid(n) blocks of 256.
void LaunchGelu(std::uint16_t* data, std::size_t n, bool tanh,
                hipStream_t stream);

/// RotaryKernel: dim3(rows, kHeads) blocks of kHalf.
void LaunchRotary(std::uint16_t* data, std::uint32_t rows,
                  std::uint32_t row_stride, std::uint32_t base_col,
                  const float* frequencies, hipStream_t stream);

/// PositionKernel over the height x width patch grid: Grid(height * width *
/// kHidden) blocks of 256.
void LaunchPosition(const std::uint16_t* input, const std::uint16_t* table,
                    std::uint16_t* output, std::uint32_t height,
                    std::uint32_t width, hipStream_t stream);

/// HeadLayoutKernel: Grid(rows * kQkv) blocks of 256.
void LaunchHeadLayout(const std::uint16_t* input, std::uint16_t* output,
                      std::uint32_t rows, std::uint32_t row_stride,
                      hipStream_t stream);

/// TileOutKernel: Grid(count * kQkv) blocks of 256.
void LaunchTileOut(const float* tile, std::uint16_t* destination,
                   std::uint32_t rows_total, std::uint32_t start,
                   std::uint32_t count, hipStream_t stream);

/// SoftmaxKernel: kHeads * count blocks of 256.
void LaunchSoftmax(const float* scores, float* probabilities,
                   std::uint32_t columns, std::uint32_t count,
                   std::uint32_t tile, float scale, hipStream_t stream);

}  // namespace gufo::minimax_h3::flat::vision
