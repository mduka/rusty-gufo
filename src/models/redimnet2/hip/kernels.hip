// Kernels of the ReDimNet2 speaker network (the authors' PyTorch code, MIT,
// see licenses/redimnet2.txt).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>

#include "src/models/nemotron_asr/hip/wmma_fragment.hpp"
#include "src/models/redimnet2/hip/kernels.hpp"

namespace gufo::models::redimnet2::kernels {
namespace {

using nemotron_asr::kernels::SaturatedHalf;

constexpr int kThreads = 256;
constexpr int kLanes = 32;  // wave32

unsigned Blocks(std::size_t elements) {
  return static_cast<unsigned>((elements + kThreads - 1) / kThreads);
}

__device__ std::size_t ThreadIndex() {
  return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ float WaveSum(float value) {
  for (int offset = kLanes / 2; offset > 0; offset /= 2)
    value += __shfl_xor(value, offset, kLanes);
  return value;
}

__device__ float Value(float x) {
  return x;
}
__device__ float Value(__half x) {
  return __half2float(x);
}

/// The sum of the 3 x 3 cells around (frame, bin) weighted by
/// weight[3 bins][3 frames]; `at` reads a cell inside the image.
template<typename At>
__device__ float Around(int frame, int bin, int frames, int bins,
                        const float* weight, At at) {
  float sum = 0.0F;
#pragma unroll
  for (int b = 0; b < 3; ++b) {
#pragma unroll
    for (int f = 0; f < 3; ++f) {
      const int row = frame + f - 1;
      const int column = bin + b - 1;
      if (row >= 0 && row < frames && column >= 0 && column < bins)
        sum += weight[b * 3 + f] * at(row, column);
    }
  }
  return sum;
}

// A block per cell, a thread per channel, for the convolutions below.
__global__ void StemKernel(const float* mel, const float* weight,
                           const float* bias, float* y, int frames, int bins) {
  const int cell = static_cast<int>(blockIdx.x);
  const int channel = static_cast<int>(threadIdx.x);
  const float sum =
      Around(cell / bins, cell % bins, frames, bins, weight + channel * 9,
             [&](int frame, int bin) { return mel[frame * bins + bin]; });
  y[static_cast<std::size_t>(cell) * blockDim.x + channel] =
      sum + bias[channel];
}

template<typename In, bool kScaled>
__global__ void DepthwiseKernel(const In* x, const float* scale,
                                const float* shift, const float* weight,
                                __half* y, int frames, int bins) {
  const int cell = static_cast<int>(blockIdx.x);
  const int channel = static_cast<int>(threadIdx.x);
  const std::size_t channels = blockDim.x;
  float times = 1.0F, plus = 0.0F;
  if constexpr (kScaled) {
    times = scale[channel];
    plus = shift[channel];
  }
  const float sum = Around(
      cell / bins, cell % bins, frames, bins, weight + channel * 9,
      [&](int frame, int bin) {
        const float value =
            Value(x[static_cast<std::size_t>(frame * bins + bin) * channels +
                    channel]);
        return kScaled ? value * times + plus : value;
      });
  y[cell * channels + channel] = SaturatedHalf(sum);
}

__global__ void PatchKernel(const __half* x, const float* weight,
                            const float* bias, float* y, int bins, int channels,
                            int bin_step, int frame_step, int groups) {
  const int cell = static_cast<int>(blockIdx.x);
  const int out = static_cast<int>(threadIdx.x);
  const int outs = static_cast<int>(blockDim.x);
  const int patches = bins / bin_step;
  const int first_frame = cell / patches * frame_step;
  const int first_bin = cell % patches * bin_step;
  const int inputs = channels / groups;
  const int first = out / (outs / groups) * inputs;
  const float* w = weight + out * inputs * bin_step * frame_step;
  float sum = bias[out];
  for (int i = 0; i < inputs; ++i)
    for (int b = 0; b < bin_step; ++b)
      for (int f = 0; f < frame_step; ++f)
        sum += w[(i * bin_step + b) * frame_step + f] *
               Value(x[static_cast<std::size_t>((first_frame + f) * bins +
                                                first_bin + b) *
                           channels +
                       first + i]);
  y[static_cast<std::size_t>(cell) * outs + out] = sum;
}

// A wave per row.
__global__ void LayerNormKernel(float* x, const float* weight,
                                const float* bias, int width, int stride) {
  float* row = x + static_cast<std::size_t>(blockIdx.x) * stride;
  const int lane = static_cast<int>(threadIdx.x);
  float sum = 0.0F;
  for (int c = lane; c < width; c += kLanes)
    sum += row[c];
  const float mean = WaveSum(sum) / static_cast<float>(width);
  float squares = 0.0F;
  for (int c = lane; c < width; c += kLanes)
    squares += (row[c] - mean) * (row[c] - mean);
  const float inverse =
      rsqrtf(WaveSum(squares) / static_cast<float>(width) + 1e-6F);
  for (int c = lane; c < width; c += kLanes)
    row[c] = (row[c] - mean) * inverse * weight[c] + bias[c];
}

__global__ void AggregateKernel(const __half* sources, const float* weights,
                                const std::uint32_t* shifts, __half* y,
                                int count, std::size_t rows,
                                std::size_t columns) {
  const std::size_t index = ThreadIndex();
  if (index >= rows * columns)
    return;
  const std::size_t row = index / columns;
  const std::size_t column = index % columns;
  float sum = 0.0F;
  for (int i = 0; i < count; ++i)
    sum += weights[i * columns + column] *
           Value(sources[(i * rows + (row >> (shifts[i] & 31U))) * columns +
                         column]);
  y[index] = SaturatedHalf(sum);
}

// A block per row, a thread per column.
__global__ void TemporalGeluKernel(const float* x, const float* weight,
                                   const float* bias, __half* y, int rows,
                                   int taps) {
  const int row = static_cast<int>(blockIdx.x);
  const int column = static_cast<int>(threadIdx.x);
  const std::size_t columns = blockDim.x;
  const int first = row - taps / 2;
  const float* w = weight + column * taps;
  float sum = bias[column];
  for (int tap = max(0, -first); tap < min(taps, rows - first); ++tap)
    sum += w[tap] * x[(first + tap) * columns + column];
  constexpr float kInverseSqrtTwo = 0.70710678118654752440F;
  y[row * columns + column] =
      SaturatedHalf(0.5F * sum * (1.0F + erff(sum * kInverseSqrtTwo)));
}

struct GeluTanh {
  __device__ static float Apply(float x) {
    constexpr float kSqrtTwoOverPi = 0.79788456080286535588F;
    return 0.5F * x *
           (1.0F + tanhf(kSqrtTwoOverPi * (x + 0.044715F * x * x * x)));
  }
};

struct Tanh {
  __device__ static float Apply(float x) { return tanhf(x); }
};

template<typename Function>
__global__ void ElementwiseKernel(const float* x, __half* y, std::size_t n) {
  const std::size_t index = ThreadIndex();
  if (index < n)
    y[index] = SaturatedHalf(Function::Apply(x[index]));
}

// A thread per column for the sums over the rows.
__global__ void MomentsKernel(const float* x, __half* y, std::size_t rows,
                              std::size_t columns) {
  const std::size_t column = ThreadIndex();
  if (column >= columns)
    return;
  float sum = 0.0F;
  for (std::size_t row = 0; row < rows; ++row)
    sum += x[row * columns + column];
  const float mean = sum / static_cast<float>(rows);
  float squares = 0.0F;
  for (std::size_t row = 0; row < rows; ++row) {
    const float d = x[row * columns + column] - mean;
    squares += d * d;
  }
  y[column] = SaturatedHalf(mean);
  y[columns + column] =
      SaturatedHalf(sqrtf(squares / static_cast<float>(rows - 1) + 1e-7F));
}

__global__ void AttentivePoolKernel(const float* x, const float* scores,
                                    float* y, std::size_t rows,
                                    std::size_t columns) {
  const std::size_t column = ThreadIndex();
  if (column >= columns)
    return;
  float best = -INFINITY;
  for (std::size_t row = 0; row < rows; ++row)
    best = fmaxf(best, scores[row * columns + column]);
  float total = 0.0F, sum = 0.0F, squares = 0.0F;
  for (std::size_t row = 0; row < rows; ++row) {
    const float weight = expf(scores[row * columns + column] - best);
    const float value = x[row * columns + column];
    total += weight;
    sum += weight * value;
    squares += weight * value * value;
  }
  const float mean = sum / total;
  y[column] = mean;
  y[columns + column] = sqrtf(fmaxf(squares / total - mean * mean, 1e-7F));
}

const __half* Half(const std::uint16_t* p) {
  return reinterpret_cast<const __half*>(p);
}
__half* Half(std::uint16_t* p) {
  return reinterpret_cast<__half*>(p);
}

}  // namespace

void Stem(const float* mel, const float* weight, const float* bias, float* y,
          std::size_t frames, std::size_t bins, std::size_t channels,
          hipStream_t stream) {
  if (frames * bins * channels > 0)
    StemKernel<<<static_cast<unsigned>(frames * bins),
                 static_cast<unsigned>(channels), 0, stream>>>(
        mel, weight, bias, y, static_cast<int>(frames), static_cast<int>(bins));
}

void LayerNorm(float* x, const float* weight, const float* bias,
               std::size_t rows, std::size_t width, std::size_t stride,
               hipStream_t stream) {
  if (rows * width > 0)
    LayerNormKernel<<<static_cast<unsigned>(rows), kLanes, 0, stream>>>(
        x, weight, bias, static_cast<int>(width), static_cast<int>(stride));
}

void Aggregate(const std::uint16_t* sources, const float* weights,
               const std::uint32_t* shifts, std::uint16_t* y, std::size_t count,
               std::size_t rows, std::size_t columns, hipStream_t stream) {
  if (rows * columns > 0)
    AggregateKernel<<<Blocks(rows * columns), kThreads, 0, stream>>>(
        Half(sources), weights, shifts, Half(y), static_cast<int>(count), rows,
        columns);
}

void Patch(const std::uint16_t* x, const float* weight, const float* bias,
           float* y, std::size_t frames, std::size_t bins, std::size_t channels,
           std::size_t out, std::size_t bin_step, std::size_t frame_step,
           std::size_t groups, hipStream_t stream) {
  const std::size_t cells = frames / frame_step * (bins / bin_step);
  if (cells * out > 0)
    PatchKernel<<<static_cast<unsigned>(cells), static_cast<unsigned>(out), 0,
                  stream>>>(
        Half(x), weight, bias, y, static_cast<int>(bins),
        static_cast<int>(channels), static_cast<int>(bin_step),
        static_cast<int>(frame_step), static_cast<int>(groups));
}

void Depthwise(const float* x, const float* weight, std::uint16_t* y,
               std::size_t frames, std::size_t bins, std::size_t channels,
               hipStream_t stream) {
  if (frames * bins * channels > 0)
    DepthwiseKernel<float, false>
        <<<static_cast<unsigned>(frames * bins),
           static_cast<unsigned>(channels), 0, stream>>>(
            x, nullptr, nullptr, weight, Half(y), static_cast<int>(frames),
            static_cast<int>(bins));
}

void DepthwiseScaled(const std::uint16_t* x, const float* scale,
                     const float* shift, const float* weight, std::uint16_t* y,
                     std::size_t frames, std::size_t bins, std::size_t channels,
                     hipStream_t stream) {
  if (frames * bins * channels > 0)
    DepthwiseKernel<__half, true>
        <<<static_cast<unsigned>(frames * bins),
           static_cast<unsigned>(channels), 0, stream>>>(
            Half(x), scale, shift, weight, Half(y), static_cast<int>(frames),
            static_cast<int>(bins));
}

void TemporalGelu(const float* x, const float* weight, const float* bias,
                  std::uint16_t* y, std::size_t rows, std::size_t columns,
                  std::size_t taps, hipStream_t stream) {
  if (rows * columns > 0)
    TemporalGeluKernel<<<static_cast<unsigned>(rows),
                         static_cast<unsigned>(columns), 0, stream>>>(
        x, weight, bias, Half(y), static_cast<int>(rows),
        static_cast<int>(taps));
}

void GeluTanhHalf(const float* x, std::uint16_t* y, std::size_t n,
                  hipStream_t stream) {
  if (n > 0)
    ElementwiseKernel<GeluTanh>
        <<<Blocks(n), kThreads, 0, stream>>>(x, Half(y), n);
}

void TanhHalf(const float* x, std::uint16_t* y, std::size_t n,
              hipStream_t stream) {
  if (n > 0)
    ElementwiseKernel<Tanh><<<Blocks(n), kThreads, 0, stream>>>(x, Half(y), n);
}

void Moments(const float* x, std::uint16_t* y, std::size_t rows,
             std::size_t columns, hipStream_t stream) {
  if (columns > 0)
    MomentsKernel<<<Blocks(columns), kThreads, 0, stream>>>(x, Half(y), rows,
                                                            columns);
}

void AttentivePool(const float* x, const float* scores, float* y,
                   std::size_t rows, std::size_t columns, hipStream_t stream) {
  if (columns > 0)
    AttentivePoolKernel<<<Blocks(columns), kThreads, 0, stream>>>(
        x, scores, y, rows, columns);
}

}  // namespace gufo::models::redimnet2::kernels
