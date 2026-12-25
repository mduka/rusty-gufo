// Kernels of the ReDimNet2 speaker network (the authors' PyTorch code, MIT,
// see licenses/redimnet2.txt).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>

#include "src/models/nemotron_asr/hip/wmma_fragment.hpp"
#include "src/models/redimnet2/hip/kernels.hpp"
#include "src/models/redimnet2/hip/rows.hpp"

namespace gufo::models::redimnet2::kernels {
namespace {

using nemotron_asr::kernels::SaturatedHalf;

constexpr int kThreads = 256;
constexpr int kLanes = 32;  // wave32
// Neighbouring bins a block computes: it reads what they share once, all of
// it before the first sum. Every image of the network has a multiple of 9.
constexpr int kStrip = 9;

unsigned Blocks(std::size_t elements, std::size_t per_block = kThreads) {
  return static_cast<unsigned>((elements + per_block - 1) / per_block);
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

// A block per strip of a frame, a thread per channel.
template<typename In, bool kScaled>
__global__ void DepthwiseKernel(const In* x, const float* scale,
                                const float* shift, const float* weight,
                                __half* y, int frames, int bins) {
  const int first = static_cast<int>(blockIdx.x) * kStrip;
  const int frame = static_cast<int>(blockIdx.y);
  const int channel = static_cast<int>(threadIdx.x);
  const std::size_t channels = blockDim.x;
  In read[3][kStrip + 2];
#pragma unroll
  for (int f = 0; f < 3; ++f) {
#pragma unroll
    for (int b = 0; b < kStrip + 2; ++b) {
      const int row = min(max(frame + f - 1, 0), frames - 1);
      const int bin = min(max(first + b - 1, 0), bins - 1);
      read[f][b] =
          x[static_cast<std::size_t>(row * bins + bin) * channels + channel];
    }
  }
  float weights[9];
#pragma unroll
  for (int i = 0; i < 9; ++i)
    weights[i] = weight[channel * 9 + i];
  float times = 1.0F, plus = 0.0F;
  if constexpr (kScaled) {
    times = scale[channel];
    plus = shift[channel];
  }
  float cells[3][kStrip + 2];
#pragma unroll
  for (int f = 0; f < 3; ++f) {
#pragma unroll
    for (int b = 0; b < kStrip + 2; ++b) {
      const int row = frame + f - 1;
      const int bin = first + b - 1;
      const float value = Value(read[f][b]);
      const bool inside = row >= 0 && row < frames && bin >= 0 && bin < bins;
      cells[f][b] = !inside ? 0.0F : kScaled ? value * times + plus : value;
    }
  }
#pragma unroll
  for (int s = 0; s < kStrip; ++s) {
    float sum = 0.0F;
#pragma unroll
    for (int b = 0; b < 3; ++b)
#pragma unroll
      for (int f = 0; f < 3; ++f)
        sum += weights[b * 3 + f] * cells[f][s + b];
    if (first + s < bins)
      y[static_cast<std::size_t>(frame * bins + first + s) * channels +
        channel] = SaturatedHalf(sum);
  }
}

// A block per strip of a row of patches, a thread per output.
__global__ void PatchKernel(const __half* x, const float* weight,
                            const float* bias, float* y, int bins, int channels,
                            int bin_step, int frame_step, int groups) {
  const int out = static_cast<int>(threadIdx.x);
  const int outs = static_cast<int>(blockDim.x);
  const int patches = bins / bin_step;
  const int first = static_cast<int>(blockIdx.x) * kStrip;
  const int row = static_cast<int>(blockIdx.y);
  const int inputs = channels / groups;
  const int first_input = out / (outs / groups) * inputs;
  const float* w = weight + out * inputs * bin_step * frame_step;
  float sums[kStrip];
#pragma unroll
  for (int s = 0; s < kStrip; ++s)
    sums[s] = bias[out];
  for (int i = 0; i < inputs; ++i)
    for (int b = 0; b < bin_step; ++b)
      for (int f = 0; f < frame_step; ++f) {
        const float times = w[(i * bin_step + b) * frame_step + f];
#pragma unroll
        for (int s = 0; s < kStrip; ++s) {
          const int bin = min(first + s, patches - 1) * bin_step + b;
          const std::size_t cell = (row * frame_step + f) * bins + bin;
          sums[s] += times * Value(x[cell * channels + first_input + i]);
        }
      }
#pragma unroll
  for (int s = 0; s < kStrip; ++s)
    if (first + s < patches)
      y[static_cast<std::size_t>(row * patches + first + s) * outs + out] =
          sums[s];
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

// Rows and columns a thread computes: 16-bit values are read in pairs, and
// what the rows share once.
constexpr int kAggregateRows = 4;
constexpr int kAggregateColumns = 2;

template<int kSources>
__global__ void AggregateKernel(const __half2* sources, const float2* weights,
                                const std::uint32_t* shifts, __half2* y,
                                std::size_t rows, std::size_t columns) {
  const std::size_t pairs = columns / kAggregateColumns;
  const std::size_t pair = ThreadIndex();
  if (pair >= pairs)
    return;
  const std::size_t first = blockIdx.y * kAggregateRows;
  __half2 values[kSources][kAggregateRows];
  float2 shares[kSources];
#pragma unroll
  for (int i = 0; i < kSources; ++i) {
    shares[i] = weights[i * pairs + pair];
#pragma unroll
    for (int r = 0; r < kAggregateRows; ++r) {
      const std::size_t row = min(first + r, rows - 1) >> (shifts[i] & 31U);
      values[i][r] = sources[(i * rows + row) * pairs + pair];
    }
  }
#pragma unroll
  for (int r = 0; r < kAggregateRows; ++r) {
    float low = 0.0F, high = 0.0F;
#pragma unroll
    for (int i = 0; i < kSources; ++i) {
      low += shares[i].x * Value(values[i][r].x);
      high += shares[i].y * Value(values[i][r].y);
    }
    if (first + r < rows)
      y[(first + r) * pairs + pair] =
          __half2{SaturatedHalf(low), SaturatedHalf(high)};
  }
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
  const auto read = [=](std::size_t row) { return x[row * columns + column]; };
  float sum = 0.0F;
  OverRows(rows, read, [&](float value) { sum += value; });
  const float mean = sum / static_cast<float>(rows);
  float squares = 0.0F;
  OverRows(rows, read, [&](float value) {
    const float d = value - mean;
    squares += d * d;
  });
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
  OverRows(
      rows, [=](std::size_t row) { return scores[row * columns + column]; },
      [&](float score) { best = fmaxf(best, score); });
  float total = 0.0F, sum = 0.0F, squares = 0.0F;
  OverRows(
      rows,
      [=](std::size_t row) {
        const std::size_t at = row * columns + column;
        return float2{x[at], scores[at]};
      },
      [&](float2 both) {
        const float weight = expf(both.y - best);
        total += weight;
        sum += weight * both.x;
        squares += weight * both.x * both.x;
      });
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

bool Aggregate(const std::uint16_t* sources, const float* weights,
               const std::uint32_t* shifts, std::uint16_t* y, std::size_t count,
               std::size_t rows, std::size_t columns, hipStream_t stream) {
  if (columns % kAggregateColumns != 0)
    return false;
  const dim3 grid(Blocks(columns / kAggregateColumns),
                  Blocks(rows, kAggregateRows));
  switch (count) {
#define GUFO_REDIMNET2_AGGREGATE(n)                                          \
  case n:                                                                    \
    if (rows * columns > 0)                                                  \
      AggregateKernel<n><<<grid, kThreads, 0, stream>>>(                     \
          reinterpret_cast<const __half2*>(sources),                         \
          reinterpret_cast<const float2*>(weights), shifts,                  \
          reinterpret_cast<__half2*>(y), rows, columns);                     \
    return true;
    GUFO_REDIMNET2_AGGREGATE(2)
    GUFO_REDIMNET2_AGGREGATE(3)
    GUFO_REDIMNET2_AGGREGATE(4)
    GUFO_REDIMNET2_AGGREGATE(5)
    GUFO_REDIMNET2_AGGREGATE(6)
    GUFO_REDIMNET2_AGGREGATE(7)
#undef GUFO_REDIMNET2_AGGREGATE
    default:
      return false;
  }
}

void Patch(const std::uint16_t* x, const float* weight, const float* bias,
           float* y, std::size_t frames, std::size_t bins, std::size_t channels,
           std::size_t out, std::size_t bin_step, std::size_t frame_step,
           std::size_t groups, hipStream_t stream) {
  const dim3 grid(Blocks(bins / bin_step, kStrip),
                  static_cast<unsigned>(frames / frame_step));
  if (static_cast<std::size_t>(grid.x) * grid.y * out > 0)
    PatchKernel<<<grid, static_cast<unsigned>(out), 0, stream>>>(
        Half(x), weight, bias, y, static_cast<int>(bins),
        static_cast<int>(channels), static_cast<int>(bin_step),
        static_cast<int>(frame_step), static_cast<int>(groups));
}

void Depthwise(const float* x, const float* weight, std::uint16_t* y,
               std::size_t frames, std::size_t bins, std::size_t channels,
               hipStream_t stream) {
  if (frames * bins * channels > 0)
    DepthwiseKernel<float, false>
        <<<dim3(Blocks(bins, kStrip), static_cast<unsigned>(frames)),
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
        <<<dim3(Blocks(bins, kStrip), static_cast<unsigned>(frames)),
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
