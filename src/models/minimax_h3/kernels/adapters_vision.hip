// Flat launchers of the MiniMax H3 vision tower's kernels
// (adapters_vision.hpp). The kernels sit in an anonymous namespace of Gufo's
// vision_tower.hip, so this translation unit includes the trimmed file once,
// as Inkling 2's adapters_vision.hip includes its encoder, and launches them
// as EncodeOneVision does.
#include "src/models/minimax_h3/kernels/adapters_vision.hpp"
#include "src/models/minimax_h3/vision_tower.hip"

namespace gufo::minimax_h3::flat::vision {

void LaunchBf16ToFloat(const std::uint16_t* input, float* output, std::size_t n,
                       hipStream_t stream) {
  vt::Bf16ToFloatKernel<<<vt::Grid(n), vt::kThreads, 0, stream>>>(input, output,
                                                                  n);
}

void LaunchBias(const float* input, const std::uint16_t* bias,
                std::uint16_t* output, std::uint32_t rows, std::uint32_t cols,
                hipStream_t stream) {
  vt::BiasKernel<<<vt::Grid(static_cast<std::size_t>(rows) * cols),
                   vt::kThreads, 0, stream>>>(
      input, bias, output, cols, static_cast<std::size_t>(rows) * cols);
}

void LaunchLayerNorm(const std::uint16_t* input, std::uint16_t* output,
                     const std::uint16_t* weight, const std::uint16_t* bias,
                     std::uint32_t rows, std::uint32_t cols,
                     hipStream_t stream) {
  vt::LayerNormKernel<<<rows, vt::kThreads, 0, stream>>>(input, output, weight,
                                                         bias, cols);
}

void LaunchAdd(const std::uint16_t* left, const std::uint16_t* right,
               std::uint16_t* output, std::size_t n, hipStream_t stream) {
  vt::AddKernel<<<vt::Grid(n), vt::kThreads, 0, stream>>>(left, right, output,
                                                          n);
}

void LaunchGelu(std::uint16_t* data, std::size_t n, bool tanh,
                hipStream_t stream) {
  vt::GeluKernel<<<vt::Grid(n), vt::kThreads, 0, stream>>>(data, n, tanh);
}

void LaunchRotary(std::uint16_t* data, std::uint32_t rows,
                  std::uint32_t row_stride, std::uint32_t base_col,
                  const float* frequencies, hipStream_t stream) {
  vt::RotaryKernel<<<dim3(rows, vt::kHeads), vt::kHalf, 0, stream>>>(
      data, rows, row_stride, base_col, frequencies);
}

void LaunchPosition(const std::uint16_t* input, const std::uint16_t* table,
                    std::uint16_t* output, std::uint32_t height,
                    std::uint32_t width, hipStream_t stream) {
  const std::uint32_t rows = height * width;
  vt::PositionKernel<<<vt::Grid(static_cast<std::size_t>(rows) * vt::kHidden),
                       vt::kThreads, 0, stream>>>(input, table, output, height,
                                                  width);
}

void LaunchHeadLayout(const std::uint16_t* input, std::uint16_t* output,
                      std::uint32_t rows, std::uint32_t row_stride,
                      hipStream_t stream) {
  vt::HeadLayoutKernel<<<vt::Grid(static_cast<std::size_t>(rows) * vt::kQkv),
                         vt::kThreads, 0, stream>>>(input, output, rows,
                                                    row_stride);
}

void LaunchTileOut(const float* tile, std::uint16_t* destination,
                   std::uint32_t rows_total, std::uint32_t start,
                   std::uint32_t count, hipStream_t stream) {
  vt::TileOutKernel<<<vt::Grid(static_cast<std::size_t>(count) * vt::kQkv),
                      vt::kThreads, 0, stream>>>(tile, destination, rows_total,
                                                 start, count);
}

void LaunchSoftmax(const float* scores, float* probabilities,
                   std::uint32_t columns, std::uint32_t count,
                   std::uint32_t tile, float scale, hipStream_t stream) {
  vt::SoftmaxKernel<<<vt::kHeads * count, vt::kThreads, 0, stream>>>(
      scores, probabilities, columns, count, tile, scale);
}

}  // namespace gufo::minimax_h3::flat::vision
