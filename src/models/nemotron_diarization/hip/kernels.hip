// Kernels of the Nemotron 3 Diarization encoder (transformers'
// Nemotron3Diarization, Apache-2.0, see licenses/transformers.txt), on the
// matrix cores as the Nemotron ASR kernels beside them.
#include "src/models/nemotron_diarization/hip/kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>

#include "src/models/nemotron_asr/hip/wmma_fragment.hpp"

namespace gufo::models::nemotron_diarization::kernels {
namespace {

using nemotron_asr::kernels::Accumulator;
using nemotron_asr::kernels::Fragment;
using nemotron_asr::kernels::LoadFragment;
using nemotron_asr::kernels::SaturatedHalf;

constexpr int kThreads = 256;
constexpr int kLanes = 32;  // wave32
constexpr int kWaves = 4;   // of an attention block, 16 dimensions each
constexpr int kDim = static_cast<int>(kHeadDim);
constexpr int kPairs = kDim / 2;

int Padded(std::size_t rows) {
  return static_cast<int>((rows + 15) / 16 * 16);
}

unsigned Blocks(std::size_t elements) {
  return static_cast<unsigned>((elements + kThreads - 1) / kThreads);
}

__device__ float WaveSum(float value) {
  for (int offset = kLanes / 2; offset > 0; offset /= 2)
    value += __shfl_xor(value, offset, kLanes);
  return value;
}

__device__ float WaveMax(float value) {
  for (int offset = kLanes / 2; offset > 0; offset /= 2)
    value = fmaxf(value, __shfl_xor(value, offset, kLanes));
  return value;
}

// One thread per rotated pair of dimensions of a head's row.
__global__ void SplitHeadsKernel(const float* qkv, const float* rope,
                                 __half* q, __half* k, __half* v, int rows,
                                 int padded, int heads) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= heads * padded * kPairs)
    return;
  const int i = index % kPairs;
  const int row = index / kPairs % padded;
  const int head = index / kPairs / padded;
  float q0 = 0.0F, q1 = 0.0F, k0 = 0.0F, k1 = 0.0F, v0 = 0.0F, v1 = 0.0F;
  if (row < rows) {
    const int width = heads * kDim;
    const float* source =
        qkv + static_cast<std::size_t>(row) * 3 * width + head * kDim + i;
    const float cosine = rope[row * kDim + i];
    const float sine = rope[row * kDim + kPairs + i];
    const float a = source[0], b = source[kPairs];
    q0 = a * cosine - b * sine;
    q1 = b * cosine + a * sine;
    const float c = source[width], d = source[width + kPairs];
    k0 = c * cosine - d * sine;
    k1 = d * cosine + c * sine;
    v0 = source[2 * width];
    v1 = source[2 * width + kPairs];
  }
  constexpr float kScale = 0.125F;  // 1 / sqrt(64)
  const int at = (head * padded + row) * kDim + i;
  q[at] = SaturatedHalf(q0 * kScale);
  q[at + kPairs] = SaturatedHalf(q1 * kScale);
  k[at] = SaturatedHalf(k0);
  k[at + kPairs] = SaturatedHalf(k1);
  const int tile = (head * padded + row / 16 * 16) * kDim + row % 16;
  v[tile + i * 16] = SaturatedHalf(v0);
  v[tile + (i + kPairs) * 16] = SaturatedHalf(v1);
}

// A block computes 16 query rows (blockIdx.x) of one head (blockIdx.y). Its
// waves take the 16-key tiles in turn for the scores, 4 query rows each for
// the softmax and 16 dimensions each for the output. LDS holds the scores
// [16][padded] and 16 inverse sums.
__global__ __launch_bounds__(kWaves * kLanes) void AttentionKernel(
    const std::uint16_t* q, const std::uint16_t* k, const std::uint16_t* v,
    __half* out, int rows, int padded, int heads) {
  extern __shared__ float scores[];
  float* inverse = scores + 16 * padded;
  const int lane = threadIdx.x % kLanes;
  const int wave = threadIdx.x / kLanes;
  const int cell = lane % 16;
  const int first = static_cast<int>(blockIdx.x) * 16;
  const int head = static_cast<int>(blockIdx.y);
  const int tiles = padded / 16;
  const int base = head * padded * kDim;

  Fragment query[kDim / 16];
#pragma unroll
  for (int step = 0; step < kDim / 16; ++step)
    query[step] = LoadFragment(q + base + (first + cell) * kDim + step * 16);
  for (int tile = wave; tile < tiles; tile += kWaves) {
    const std::uint16_t* key = k + base + (tile * 16 + cell) * kDim;
    Fragment keys[kDim / 16];
#pragma unroll
    for (int step = 0; step < kDim / 16; ++step)
      keys[step] = LoadFragment(key + step * 16);
    Accumulator acc = {};
#pragma unroll
    for (int step = 0; step < kDim / 16; ++step)
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(query[step], keys[step],
                                                       acc);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      scores[(2 * i + lane / 16) * padded + tile * 16 + cell] = acc[i];
  }
  __syncthreads();

  // The softmax's exponentials, zero for the rows past `rows`.
  for (int t = wave; t < 16; t += kWaves) {
    float* row = scores + t * padded;
    float best = -INFINITY;
    for (int j = lane; j < rows; j += kLanes)
      best = fmaxf(best, row[j]);
    best = WaveMax(best);
    float sum = 0.0F;
    for (int j = lane; j < padded; j += kLanes) {
      const float e = j < rows ? expf(row[j] - best) : 0.0F;
      sum += e;
      row[j] = e;
    }
    sum = WaveSum(sum);
    if (lane == 0)
      inverse[t] = 1.0F / sum;
  }
  __syncthreads();

  const float* weights = scores + cell * padded;
  const std::uint16_t* values = v + base + (wave * 16 + cell) * 16;
  Accumulator acc = {};
  for (int tile = 0; tile < tiles; ++tile) {
    Fragment a;
#pragma unroll
    for (int e = 0; e < 16; ++e)
      a[e] = static_cast<_Float16>(weights[tile * 16 + e]);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
        a, LoadFragment(values + tile * 16 * kDim), acc);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int t = 2 * i + lane / 16;
    if (first + t < rows)
      out[(first + t) * heads * kDim + head * kDim + wave * 16 + cell] =
          SaturatedHalf(acc[i] * inverse[t]);
  }
}

__global__ void GeluHalfKernel(const float* x, __half* y, std::size_t n) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= n)
    return;
  constexpr float kInverseSqrtTwo = 0.70710678118654752440F;
  const float value = x[index];
  y[index] =
      SaturatedHalf(0.5F * value * (1.0F + erff(value * kInverseSqrtTwo)));
}

__global__ void NeighboursKernel(const std::uint16_t* x, std::uint16_t* y,
                                 std::size_t rows, std::size_t width) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= rows * 3 * width)
    return;
  const std::size_t c = index % width;
  const std::size_t side = index / width % 3;
  // The row plus one, so that the row before the first is 0.
  const std::size_t source = index / width / 3 + side;
  y[index] = source == 0 || source > rows ? std::uint16_t{0}
                                          : x[(source - 1) * width + c];
}

}  // namespace

void SplitHeads(const float* qkv, const float* rope, std::uint16_t* q,
                std::uint16_t* k, std::uint16_t* v, std::size_t rows,
                std::size_t heads, hipStream_t stream) {
  const int padded = Padded(rows);
  const std::size_t pairs = heads * padded * kPairs;
  if (pairs == 0)
    return;
  SplitHeadsKernel<<<Blocks(pairs), kThreads, 0, stream>>>(
      qkv, rope, reinterpret_cast<__half*>(q), reinterpret_cast<__half*>(k),
      reinterpret_cast<__half*>(v), static_cast<int>(rows), padded,
      static_cast<int>(heads));
}

bool Attention(const std::uint16_t* q, const std::uint16_t* k,
               const std::uint16_t* v, std::uint16_t* out, std::size_t rows,
               std::size_t heads, hipStream_t stream) {
  const auto aligned = [](const void* p) {
    return reinterpret_cast<std::uintptr_t>(p) % 16 == 0;
  };
  if (rows > kMaxRows || !aligned(q) || !aligned(k) || !aligned(v))
    return false;
  if (rows == 0 || heads == 0)
    return true;
  const int padded = Padded(rows);
  const dim3 grid(static_cast<unsigned>(padded / 16),
                  static_cast<unsigned>(heads));
  const std::size_t shared = (16 * padded + 16) * sizeof(float);
  AttentionKernel<<<grid, kWaves * kLanes, shared, stream>>>(
      q, k, v, reinterpret_cast<__half*>(out), static_cast<int>(rows), padded,
      static_cast<int>(heads));
  return true;
}

void GeluHalf(const float* x, std::uint16_t* y, std::size_t n,
              hipStream_t stream) {
  if (n > 0)
    GeluHalfKernel<<<Blocks(n), kThreads, 0, stream>>>(
        x, reinterpret_cast<__half*>(y), n);
}

void Neighbours(const std::uint16_t* x, std::uint16_t* y, std::size_t rows,
                std::size_t width, hipStream_t stream) {
  if (rows * width > 0)
    NeighboursKernel<<<Blocks(rows * 3 * width), kThreads, 0, stream>>>(
        x, y, rows, width);
}

}  // namespace gufo::models::nemotron_diarization::kernels
