// Kernels of the TitaNet speaker network (NVIDIA NeMo, Apache-2.0, see
// licenses/NeMo.txt).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>

#include "src/models/nemotron_asr/hip/wmma_fragment.hpp"
#include "src/models/redimnet2/hip/rows.hpp"
#include "src/models/titanet/hip/kernels.hpp"

namespace gufo::models::titanet::kernels {
namespace {

using nemotron_asr::kernels::SaturatedHalf;
using redimnet2::kernels::OverRows;

constexpr int kThreads = 256;
// Rows a block of the convolution computes: it reads what they share once,
// all of it before the first sum.
constexpr int kStrip = 8;

unsigned Blocks(std::size_t elements, std::size_t per_block = kThreads) {
  return static_cast<unsigned>((elements + per_block - 1) / per_block);
}

__device__ std::size_t ThreadIndex() {
  return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

// A block per strip of rows, a thread per column.
template<int kTaps>
__global__ void TemporalKernel(const float* x, const float* weight, __half* y,
                               int rows) {
  const int first = static_cast<int>(blockIdx.x) * kStrip;
  const int column = static_cast<int>(threadIdx.x);
  const std::size_t columns = blockDim.x;
  constexpr int kRead = kStrip + kTaps - 1;
  float values[kRead];
#pragma unroll
  for (int i = 0; i < kRead; ++i) {
    const int row = min(max(first + i - kTaps / 2, 0), rows - 1);
    values[i] = x[row * columns + column];
  }
  float weights[kTaps];
#pragma unroll
  for (int tap = 0; tap < kTaps; ++tap)
    weights[tap] = weight[column * kTaps + tap];
#pragma unroll
  for (int i = 0; i < kRead; ++i) {
    const int row = first + i - kTaps / 2;
    if (row < 0 || row >= rows)
      values[i] = 0.0F;
  }
#pragma unroll
  for (int s = 0; s < kStrip; ++s) {
    float sum = 0.0F;
#pragma unroll
    for (int tap = 0; tap < kTaps; ++tap)
      sum += weights[tap] * values[s + tap];
    if (first + s < rows)
      y[(first + s) * columns + column] = SaturatedHalf(sum);
  }
}

__global__ void GateKernel(float* x, const float* scores, std::size_t n,
                           std::size_t columns, bool relu) {
  const std::size_t index = ThreadIndex();
  if (index >= n)
    return;
  const float value = x[index] / (1.0F + expf(-scores[index % columns]));
  x[index] = relu ? fmaxf(value, 0.0F) : value;
}

__global__ void ScaledTanhKernel(const float* x, const float* scale,
                                 const float* shift, __half* y, std::size_t n,
                                 std::size_t columns) {
  const std::size_t index = ThreadIndex();
  if (index >= n)
    return;
  const std::size_t column = index % columns;
  y[index] = SaturatedHalf(tanhf(x[index] * scale[column] + shift[column]));
}

__device__ float Deviation(float variance) {
  return sqrtf(fmaxf(variance, 1e-10F));
}

// A thread per column for the sums over the rows.
template<bool kDeviations>
__global__ void MomentsKernel(const float* x, __half* y, std::size_t rows,
                              std::size_t columns) {
  const std::size_t column = ThreadIndex();
  if (column >= columns)
    return;
  const auto read = [=](std::size_t row) { return x[row * columns + column]; };
  float sum = 0.0F;
  OverRows(rows, read, [&](float value) { sum += value; });
  const float mean = sum / static_cast<float>(rows);
  y[column] = SaturatedHalf(mean);
  if constexpr (kDeviations) {
    float squares = 0.0F;
    OverRows(rows, read, [&](float value) {
      const float d = value - mean;
      squares += d * d;
    });
    y[columns + column] =
        SaturatedHalf(Deviation(squares / static_cast<float>(rows)));
  }
}

__global__ void AttentiveMomentsKernel(const float* x, const float* scores,
                                       float* y, std::size_t rows,
                                       std::size_t columns) {
  const std::size_t column = ThreadIndex();
  if (column >= columns)
    return;
  float best = -INFINITY;
  OverRows(
      rows, [=](std::size_t row) { return scores[row * columns + column]; },
      [&](float score) { best = fmaxf(best, score); });
  const auto read = [=](std::size_t row) {
    const std::size_t at = row * columns + column;
    return float2{x[at], scores[at]};
  };
  float total = 0.0F, sum = 0.0F;
  OverRows(rows, read, [&](float2 both) {
    const float weight = expf(both.y - best);
    total += weight;
    sum += weight * both.x;
  });
  const float mean = sum / total;
  float squares = 0.0F;
  OverRows(rows, read, [&](float2 both) {
    const float d = both.x - mean;
    squares += expf(both.y - best) * d * d;
  });
  y[column] = mean;
  y[columns + column] = Deviation(squares / total);
}

__half* Half(std::uint16_t* p) {
  return reinterpret_cast<__half*>(p);
}

}  // namespace

bool Temporal(const float* x, const float* weight, std::uint16_t* y,
              std::size_t rows, std::size_t columns, std::size_t taps,
              hipStream_t stream) {
  switch (taps) {
#define GUFO_TITANET_TEMPORAL(n)                                             \
  case n:                                                                    \
    if (rows * columns > 0)                                                  \
      TemporalKernel<n><<<Blocks(rows, kStrip),                              \
                          static_cast<unsigned>(columns), 0, stream>>>(      \
          x, weight, Half(y), static_cast<int>(rows));                       \
    return true;
    GUFO_TITANET_TEMPORAL(1)
    GUFO_TITANET_TEMPORAL(3)
    GUFO_TITANET_TEMPORAL(7)
    GUFO_TITANET_TEMPORAL(11)
    GUFO_TITANET_TEMPORAL(15)
#undef GUFO_TITANET_TEMPORAL
    default:
      return false;
  }
}

void Gate(float* x, const float* scores, std::size_t rows, std::size_t columns,
          bool relu, hipStream_t stream) {
  const std::size_t n = rows * columns;
  if (n > 0)
    GateKernel<<<Blocks(n), kThreads, 0, stream>>>(x, scores, n, columns, relu);
}

void ScaledTanh(const float* x, const float* scale, const float* shift,
                std::uint16_t* y, std::size_t rows, std::size_t columns,
                hipStream_t stream) {
  const std::size_t n = rows * columns;
  if (n > 0)
    ScaledTanhKernel<<<Blocks(n), kThreads, 0, stream>>>(x, scale, shift,
                                                         Half(y), n, columns);
}

void Means(const float* x, std::uint16_t* y, std::size_t rows,
           std::size_t columns, hipStream_t stream) {
  if (columns > 0)
    MomentsKernel<false>
        <<<Blocks(columns), kThreads, 0, stream>>>(x, Half(y), rows, columns);
}

void Moments(const float* x, std::uint16_t* y, std::size_t rows,
             std::size_t columns, hipStream_t stream) {
  if (columns > 0)
    MomentsKernel<true>
        <<<Blocks(columns), kThreads, 0, stream>>>(x, Half(y), rows, columns);
}

void AttentiveMoments(const float* x, const float* scores, float* y,
                      std::size_t rows, std::size_t columns,
                      hipStream_t stream) {
  if (columns > 0)
    AttentiveMomentsKernel<<<Blocks(columns), kThreads, 0, stream>>>(
        x, scores, y, rows, columns);
}

}  // namespace gufo::models::titanet::kernels
