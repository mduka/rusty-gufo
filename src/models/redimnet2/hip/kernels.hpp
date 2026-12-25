#ifndef GUFO_MODELS_REDIMNET2_KERNELS_HPP_
#define GUFO_MODELS_REDIMNET2_KERNELS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

// What the ReDimNet2 speaker network needs beside the kernels of Nemotron 3.5
// ASR (matrix-core products, conversions) and Nemotron 3 Diarization (full
// attention, the exact GELU). Two-dimensional activations are
// [frames][bins][channels] and one-dimensional ones [frames][columns] with
// columns = bins * channels, so both are the same rows in memory. float16
// travels as raw std::uint16_t bits.
namespace gufo::models::redimnet2::kernels {

/// Channels a depthwise convolution takes at most: a block holds one cell.
inline constexpr std::size_t kMaxChannels = 1024;

/// y[frames][bins][channels] = mel[frames][bins] convolved with
/// weight[channels][3 bins][3 frames], zeros past the edges, plus bias.
void Stem(const float* mel, const float* weight, const float* bias, float* y,
          std::size_t frames, std::size_t bins, std::size_t channels,
          hipStream_t stream);

/// Normalizes the first `width` values of every row of `stride` in place
/// (epsilon 1e-6), times weight plus bias.
void LayerNorm(float* x, const float* weight, const float* bias,
               std::size_t rows, std::size_t width, std::size_t stride,
               hipStream_t stream);

/// y[r][c] = sum over i of weights[i][c] * sources[i][r >> shifts[i]][c]:
/// source i lies at i * rows * columns and has a row per 2^shifts[i] rows.
/// Returns false, nothing launched, unless there are 2 to 7 sources and an
/// even number of columns.
bool Aggregate(const std::uint16_t* sources, const float* weights,
               const std::uint32_t* shifts, std::uint16_t* y, std::size_t count,
               std::size_t rows, std::size_t columns, hipStream_t stream);

/// The grouped convolution whose steps are its kernel, y[frames /
/// frame_step][bins / bin_step][out] from x[frames][bins][channels] and
/// weight[out][channels / groups][bin_step][frame_step], plus bias.
void Patch(const std::uint16_t* x, const float* weight, const float* bias,
           float* y, std::size_t frames, std::size_t bins, std::size_t channels,
           std::size_t out, std::size_t bin_step, std::size_t frame_step,
           std::size_t groups, hipStream_t stream);

/// y[frames][bins][channels] = every channel of x convolved with its
/// weight[channels][3 bins][3 frames], zeros past the edges.
void Depthwise(const float* x, const float* weight, std::uint16_t* y,
               std::size_t frames, std::size_t bins, std::size_t channels,
               hipStream_t stream);

/// Depthwise over x * scale[channels] + shift[channels].
void DepthwiseScaled(const std::uint16_t* x, const float* scale,
                     const float* shift, const float* weight, std::uint16_t* y,
                     std::size_t frames, std::size_t bins, std::size_t channels,
                     hipStream_t stream);

/// y[rows][columns] = gelu(every column of x convolved over the rows with its
/// weight[columns][taps], zeros past the ends, plus bias), with the error
/// function.
void TemporalGelu(const float* x, const float* weight, const float* bias,
                  std::uint16_t* y, std::size_t rows, std::size_t columns,
                  std::size_t taps, hipStream_t stream);

/// y = gelu(x) in its tanh approximation over n elements.
void GeluTanhHalf(const float* x, std::uint16_t* y, std::size_t n,
                  hipStream_t stream);

/// y = tanh(x) over n elements.
void TanhHalf(const float* x, std::uint16_t* y, std::size_t n,
              hipStream_t stream);

/// y = [means of x's columns | their standard deviations, sqrt(the unbiased
/// variance + 1e-7)].
void Moments(const float* x, std::uint16_t* y, std::size_t rows,
             std::size_t columns, hipStream_t stream);

/// Moments weighted by the softmax of every column of `scores`: y = [means |
/// sqrt(max(E[x^2] - mean^2, 1e-7))].
void AttentivePool(const float* x, const float* scores, float* y,
                   std::size_t rows, std::size_t columns, hipStream_t stream);

}  // namespace gufo::models::redimnet2::kernels

#endif  // GUFO_MODELS_REDIMNET2_KERNELS_HPP_
