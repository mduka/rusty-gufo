#include <hip/hip_bfloat16.h>

#include <cmath>

#include "src/models/qwen/vision/kernels.hpp"

namespace gufo::models::qwen::vision {
namespace {
using Bf16 = hip_bfloat16;
constexpr unsigned kThreads = 256;

__device__ __forceinline__ float Round(float x) {
  return static_cast<float>(Bf16(x));
}

__global__ void Patchify(const std::uint8_t* pixels, Bf16* patches,
                         unsigned width, unsigned grid_width, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kPatchDim)
    return;
  const unsigned patch = i / kPatchDim;
  const unsigned element = i % kPatchDim;
  const unsigned merge = patch / 4;
  const unsigned y = (merge / (grid_width / 2)) * 2 + (patch % 4) / 2;
  const unsigned x = (merge % (grid_width / 2)) * 2 + patch % 2;
  const unsigned channel = element / (2 * 16 * 16);
  const unsigned spatial = element % (16 * 16);
  const unsigned pixel =
      ((y * 16 + spatial / 16) * width + x * 16 + spatial % 16) * 3;
  // Match rescale_and_normalize: multiply by 1/255 then subtract/divide.
  patches[i] = Bf16(
      (static_cast<float>(pixels[pixel + channel]) * (1.0F / 255.0F) - 0.5F) /
      0.5F);
}

__global__ void PatchPosition(float* hidden, const float* bias,
                              const float* positions, unsigned grid_height,
                              unsigned grid_width, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kHidden)
    return;
  const unsigned patch = i / kHidden;
  const unsigned dim = i % kHidden;
  const unsigned merge = patch / 4;
  const unsigned y = (merge / (grid_width / 2)) * 2 + (patch % 4) / 2;
  const unsigned x = (merge % (grid_width / 2)) * 2 + patch % 2;
  const float fy = static_cast<float>(y) * (47.0F / (grid_height - 1));
  const float fx = static_cast<float>(x) * (47.0F / (grid_width - 1));
  const unsigned y0 = min(static_cast<unsigned>(fy), 47U);
  const unsigned x0 = min(static_cast<unsigned>(fx), 47U);
  const unsigned y1 = min(y0 + 1, 47U);
  const unsigned x1 = min(x0 + 1, 47U);
  const float wy = fy - y0;
  const float wx = fx - x0;
  // The reference sums four interpolation products in this order.
  float position =
      positions[(y0 * 48 + x0) * kHidden + dim] * ((1 - wy) * (1 - wx));
  position += positions[(y0 * 48 + x1) * kHidden + dim] * ((1 - wy) * wx);
  position += positions[(y1 * 48 + x0) * kHidden + dim] * (wy * (1 - wx));
  position += positions[(y1 * 48 + x1) * kHidden + dim] * (wy * wx);
  hidden[i] = Round(Round(Round(hidden[i]) + bias[dim]) + Round(position));
}

__global__ void LayerNorm(const float* input, Bf16* output, const float* weight,
                          const float* bias, unsigned width) {
  const unsigned row = blockIdx.x;
  __shared__ float sum[kThreads];
  float value = 0;
  for (unsigned j = threadIdx.x; j < width; j += kThreads)
    value += input[row * width + j];
  sum[threadIdx.x] = value;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      sum[threadIdx.x] += sum[threadIdx.x + stride];
    __syncthreads();
  }
  const float mean = sum[0] / width;
  __syncthreads();
  value = 0;
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    const float centered = input[row * width + j] - mean;
    value += centered * centered;
  }
  sum[threadIdx.x] = value;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      sum[threadIdx.x] += sum[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(sum[0] / width + 1e-6F);
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    output[row * width + j] =
        Bf16((input[row * width + j] - mean) * scale * weight[j] + bias[j]);
  }
}

__global__ void BiasResidual(float* hidden, const float* projection,
                             const float* bias, unsigned size, unsigned width) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size)
    hidden[i] = Round(hidden[i] + Round(projection[i] + bias[i % width]));
}

__global__ void Activate(const float* input, const float* bias, Bf16* output,
                         unsigned size, unsigned width, bool approximate) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size)
    return;
  const float x = Round(input[i] + bias[i % width]);
  const float gelu = approximate
                         ? 0.5F * x *
                               (1.0F + tanhf(0.7978845608028654F *
                                             (x + 0.044715F * x * x * x)))
                         : 0.5F * x * (1.0F + erff(x * 0.7071067811865475F));
  output[i] = Bf16(gelu);
}

__global__ void QkvRope(const float* input, const float* bias, Bf16* q, Bf16* k,
                        Bf16* v, unsigned count, unsigned grid_width) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kHidden)
    return;
  const unsigned token = i / kHidden;
  const unsigned head = (i % kHidden) / kHeadDim;
  const unsigned d = i % kHeadDim;
  const unsigned pair = d % (kHeadDim / 2);
  const unsigned merge = token / 4;
  const unsigned y = (merge / (grid_width / 2)) * 2 + (token % 4) / 2;
  const unsigned x = (merge % (grid_width / 2)) * 2 + token % 2;
  const unsigned position = pair < kHeadDim / 4 ? y : x;
  const float angle =
      position / powf(10000.0F, static_cast<float>(pair % (kHeadDim / 4)) /
                                    (kHeadDim / 4));
  const float cosine = cosf(angle);
  const float sine = sinf(angle);
  const unsigned first = head * kHeadDim + pair;
  const unsigned base = token * 3 * kHidden;
  const float q0 = Round(input[base + first] + bias[first]);
  const float q1 =
      Round(input[base + first + kHeadDim / 2] + bias[first + kHeadDim / 2]);
  const float k0 = Round(input[base + kHidden + first] + bias[kHidden + first]);
  const float k1 = Round(input[base + kHidden + first + kHeadDim / 2] +
                         bias[kHidden + first + kHeadDim / 2]);
  const unsigned target = (head * count + token) * kHeadDim + d;
  q[target] = Bf16(d < kHeadDim / 2 ? q0 * cosine - q1 * sine
                                    : q1 * cosine + q0 * sine);
  k[target] = Bf16(d < kHeadDim / 2 ? k0 * cosine - k1 * sine
                                    : k1 * cosine + k0 * sine);
  v[target] = Bf16(input[base + 2 * kHidden + head * kHeadDim + d] +
                   bias[2 * kHidden + head * kHeadDim + d]);
}

// Fused attention for one head and 128 queries: BF16 QK matrix
// instructions, an online softmax and an FP32 value product, so neither the
// scores nor the probabilities go through global memory. The head dimension
// (72) is zero-padded to 80 for the K-steps of the QK product.
using Fragment = __attribute__((ext_vector_type(16))) short;
using Accumulator = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ Fragment LoadRow(const Bf16* row, unsigned d) {
  union {
    Fragment f;
    uint4 u[2];
  } value;
  const auto* x = reinterpret_cast<const uint4*>(row + d);
  value.u[0] = x[0];
  value.u[1] = d + 16 <= kHeadDim ? x[1] : uint4{0, 0, 0, 0};
  return value.f;
}

__global__ __launch_bounds__(256) void FusedAttention(
    const Bf16* q, const Bf16* k, const Bf16* v, Bf16* output, unsigned count) {
  constexpr unsigned kQueries = 128, kKeys = 32;
  __shared__ float p[kKeys][kQueries + 1], values[kKeys][kHeadDim + 1],
      stats[kQueries][3];
  const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const unsigned first = blockIdx.x * kQueries, head = blockIdx.y;
  const std::size_t offset = std::size_t{head} * count * kHeadDim;
  q += offset;
  k += offset;
  v += offset;
  if (tid < kQueries) {
    stats[tid][0] = -INFINITY;
    stats[tid][1] = 0;
  }
  float accum[4][9]{};
  const float scale = rsqrtf(static_cast<float>(kHeadDim));
  for (unsigned base = 0; base < count; base += kKeys) {
    for (unsigned qoff = 0; qoff < kQueries; qoff += 64) {
      Accumulator dot{};
      const unsigned qr = first + qoff + (wave / 2) * 16 + lane % 16;
      const unsigned kr = base + (wave % 2) * 16 + lane % 16;
#pragma unroll
      for (unsigned d = 0; d < kHeadDim; d += 16) {
        const Fragment a = qr < count
                               ? LoadRow(q + std::size_t{qr} * kHeadDim, d)
                               : Fragment{};
        const Fragment b = kr < count
                               ? LoadRow(k + std::size_t{kr} * kHeadDim, d)
                               : Fragment{};
        dot = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, dot);
      }
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned row = qoff + (wave / 2) * 16 + 2 * i + lane / 16;
        const unsigned key = (wave % 2) * 16 + lane % 16;
        p[key][row] = base + key < count ? dot[i] * scale : -INFINITY;
      }
    }
    for (unsigned i = tid; i < kKeys * kHeadDim; i += blockDim.x) {
      const unsigned key = i / kHeadDim, d = i % kHeadDim;
      values[key][d] =
          base + key < count
              ? static_cast<float>(v[std::size_t{base + key} * kHeadDim + d])
              : 0.0F;
    }
    __syncthreads();
    for (unsigned qoff = 0; qoff < kQueries; qoff += 64) {
      const unsigned row = qoff + tid / 4, l = tid % 4;
      float maximum = -INFINITY;
#pragma unroll
      for (unsigned key = l; key < kKeys; key += 4)
        maximum = fmaxf(maximum, p[key][row]);
      maximum = fmaxf(maximum, __shfl_xor(maximum, 2, 4));
      maximum = fmaxf(maximum, __shfl_xor(maximum, 1, 4));
      const float previous = stats[row][0];
      maximum = fmaxf(maximum, previous);
      const float correction = expf(previous - maximum);
      float sum = 0;
#pragma unroll
      for (unsigned key = l; key < kKeys; key += 4) {
        const float e = expf(p[key][row] - maximum);
        p[key][row] = e;
        sum += e;
      }
      sum += __shfl_xor(sum, 2, 4);
      sum += __shfl_xor(sum, 1, 4);
      if (l == 0) {
        stats[row][0] = maximum;
        stats[row][1] = stats[row][1] * correction + sum;
        stats[row][2] = correction;
      }
    }
    __syncthreads();
#pragma unroll
    for (unsigned y = 0; y < 4; ++y) {
      const float correction = stats[tid / 8 + y * 32][2];
#pragma unroll
      for (unsigned x = 0; x < 9; ++x)
        accum[y][x] *= correction;
    }
#pragma unroll 4
    for (unsigned key = 0; key < kKeys; ++key)
#pragma unroll
      for (unsigned y = 0; y < 4; ++y) {
        const float probability = p[key][tid / 8 + y * 32];
#pragma unroll
        for (unsigned x = 0; x < 9; ++x)
          accum[y][x] =
              fmaf(values[key][tid % 8 + x * 8], probability, accum[y][x]);
      }
    __syncthreads();
  }
#pragma unroll
  for (unsigned y = 0; y < 4; ++y) {
    const unsigned row = tid / 8 + y * 32, query = first + row;
    if (query >= count)
      continue;
    const float denominator = stats[row][1];
#pragma unroll
    for (unsigned x = 0; x < 9; ++x)
      output[std::size_t{query} * kHidden + head * kHeadDim + tid % 8 + x * 8] =
          Bf16(accum[y][x] / denominator);
  }
}

__global__ void Finish(float* output, const float* bias, unsigned size,
                       unsigned width) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size)
    output[i] = Round(output[i] + bias[i % width]);
}

__global__ void InjectRows(float* hidden, const float* embedding,
                           std::uint32_t rows, std::uint32_t width,
                           std::uint32_t hc) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * width * hc)
    return;
  const auto row = i / (width * hc);
  hidden[i] = embedding[row * width + i % width];
}

unsigned Blocks(unsigned size) {
  return (size + kThreads - 1) / kThreads;
}
}  // namespace

void LaunchPatchify(const std::uint8_t* pixels, void* patches, unsigned width,
                    unsigned grid_width, unsigned count, hipStream_t stream) {
  Patchify<<<Blocks(count * kPatchDim), kThreads, 0, stream>>>(
      pixels, static_cast<Bf16*>(patches), width, grid_width, count);
}

void LaunchPatchPosition(float* hidden, const float* bias,
                         const float* positions, unsigned grid_height,
                         unsigned grid_width, unsigned count,
                         hipStream_t stream) {
  PatchPosition<<<Blocks(count * kHidden), kThreads, 0, stream>>>(
      hidden, bias, positions, grid_height, grid_width, count);
}

void LaunchLayerNorm(const float* input, void* output, const float* weight,
                     const float* bias, unsigned rows, unsigned width,
                     hipStream_t stream) {
  LayerNorm<<<rows, kThreads, 0, stream>>>(input, static_cast<Bf16*>(output),
                                           weight, bias, width);
}

void LaunchBiasResidual(float* hidden, const float* projection,
                        const float* bias, unsigned size, unsigned width,
                        hipStream_t stream) {
  BiasResidual<<<Blocks(size), kThreads, 0, stream>>>(hidden, projection, bias,
                                                      size, width);
}

void LaunchActivate(const float* input, const float* bias, void* output,
                    unsigned size, unsigned width, bool approximate,
                    hipStream_t stream) {
  Activate<<<Blocks(size), kThreads, 0, stream>>>(
      input, bias, static_cast<Bf16*>(output), size, width, approximate);
}

void LaunchQkvRope(const float* input, const float* bias, void* q, void* k,
                   void* v, unsigned count, unsigned grid_width,
                   hipStream_t stream) {
  QkvRope<<<Blocks(count * kHidden), kThreads, 0, stream>>>(
      input, bias, static_cast<Bf16*>(q), static_cast<Bf16*>(k),
      static_cast<Bf16*>(v), count, grid_width);
}

void LaunchFusedAttention(const void* q, const void* k, const void* v,
                          void* output, unsigned count, hipStream_t stream) {
  FusedAttention<<<dim3((count + 127) / 128, kHeads), 256, 0, stream>>>(
      static_cast<const Bf16*>(q), static_cast<const Bf16*>(k),
      static_cast<const Bf16*>(v), static_cast<Bf16*>(output), count);
}

void LaunchFinish(float* output, const float* bias, unsigned size,
                  unsigned width, hipStream_t stream) {
  Finish<<<Blocks(size), kThreads, 0, stream>>>(output, bias, size, width);
}

void LaunchInjectRows(float* hidden, const float* embedding, std::uint32_t rows,
                      std::uint32_t width, std::uint32_t hc,
                      hipStream_t stream) {
  InjectRows<<<(rows * width * hc + 255) / 256, 256, 0, stream>>>(
      hidden, embedding, rows, width, hc);
}

}  // namespace gufo::models::qwen::vision
