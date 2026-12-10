// rusty-gufo: Gufo v0.40.0's src/models/minimax_h3/vision_tower.hip,
// trimmed to whole line ranges, each verbatim: lines 1-388 (includes,
// helpers, the ten kernels, kThreads and Grid), 466-468 (the end of
// namespaces vt and anonymous) and 1084-1086 (the end of the namespace
// and of the ENGINE_ENABLE_HIP block). The host code between them
// (weights, EncodeVision) is Rust (src/models/minimax_h3/src
// /vision_tower.rs); kernels/adapters_vision.hip includes this file
// once and launches the kernels with the host code's grids.

// Qwen3-VL vision tower, model-private to MiniMax H3 (issue #177 FL2VA
// keyframe conditioning). Semantics mirror transformers'
// Qwen3VLVisionModel exactly as pinned by the sibling reference port in
// src/models/qwen_image_21/hip/pipeline.cpp (EncodeVision/VisionMerge); no
// qwen_image_21 symbol is linked or shared (repo policy: kernels stay
// model-private). Config: depth 27, hidden 1152, heads 16 (dim 72),
// intermediate 4304 gelu_pytorch_tanh, mergers with erf-GELU, LayerNorm
// eps 1e-6 everywhere, deepstack taps after blocks 8/16/24 with
// postshuffle norm, final merger to out_hidden_size 5120.

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gufo/ext/experimental/rocblas_gemm.hpp>
#include "src/models/minimax_h3/runtime.hpp"
#include "src/models/minimax_h3/vision_tower.hpp"

#if defined(ENGINE_ENABLE_HIP)

namespace gufo::minimax_h3 {
namespace {

namespace vt {

constexpr std::uint32_t kHidden = 1152U;
constexpr std::uint32_t kHeads = 16U;
constexpr std::uint32_t kHeadDim = 72U;
constexpr std::uint32_t kHalf = 36U;
constexpr std::uint32_t kQkv = 3456U;
constexpr std::uint32_t kIntermediate = 4304U;
constexpr std::uint32_t kMergeIn = 4608U;
constexpr std::uint32_t kOut = 5120U;
constexpr std::uint32_t kPatchDim = 1536U;
constexpr std::uint32_t kDepth = 27U;
constexpr float kNormEpsilon = 1.0e-6F;

void Fail(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool Checked(std::string_view phase, std::string* error) {
  const hipError_t status = hipGetLastError();
  if (status == hipSuccess) {
    return true;
  }
  Fail(error, std::string("MiniMax H3 vision tower ") + std::string(phase) +
                  " launch: " + hipGetErrorString(status));
  return false;
}

class Buffer {
public:
  Buffer() = default;
  ~Buffer() { Reset(); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept : data_(other.data_), bytes_(other.bytes_) {
    other.data_ = nullptr;
    other.bytes_ = 0;
  }
  Buffer& operator=(Buffer&& other) noexcept {
    if (this != &other) {
      Reset();
      data_ = other.data_;
      bytes_ = other.bytes_;
      other.data_ = nullptr;
      other.bytes_ = 0;
    }
    return *this;
  }
  [[nodiscard]] bool Allocate(std::size_t bytes, std::string* error) {
    Reset();
    if (bytes == 0) {
      return true;
    }
    const hipError_t status = hipMalloc(&data_, bytes);
    if (status != hipSuccess) {
      Fail(error, std::string("allocate MiniMax H3 vision tower buffer: ") +
                      hipGetErrorString(status));
      return false;
    }
    bytes_ = bytes;
    return true;
  }
  void Reset() noexcept {
    if (data_ != nullptr) {
      (void)hipFree(data_);
      data_ = nullptr;
    }
    bytes_ = 0;
  }
  template<typename T>
  [[nodiscard]] T* As() noexcept {
    return static_cast<T*>(data_);
  }
  template<typename T>
  [[nodiscard]] const T* As() const noexcept {
    return static_cast<const T*>(data_);
  }
  [[nodiscard]] void* data() noexcept { return data_; }
  [[nodiscard]] const void* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

private:
  void* data_{nullptr};
  std::size_t bytes_{0};
};

// --- bf16 helpers -----------------------------------------------------------

__device__ __forceinline__ float B2F(std::uint16_t bits) {
  return __uint_as_float(static_cast<std::uint32_t>(bits) << 16U);
}
__device__ __forceinline__ std::uint16_t F2B(float value) {
  const std::uint32_t bits = __float_as_uint(value);
  if ((bits & 0x7F800000U) == 0x7F800000U) {
    return static_cast<std::uint16_t>((bits | 0x0040U) >> 16U);
  }
  const std::uint32_t rounding = 0x7FFFU + ((bits >> 16U) & 1U);
  return static_cast<std::uint16_t>((bits + rounding) >> 16U);
}
__device__ __forceinline__ float RoundB(float value) {
  return B2F(F2B(value));
}

__global__ void Bf16ToFloatKernel(const std::uint16_t* input, float* output,
                                  std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    output[i] = B2F(input[i]);
  }
}

// Linear epilogue: f32 GEMM result plus f32 bias, one bf16 conversion
// (PyTorch addmm semantics; matches the sibling reference Bias kernel).
__global__ void BiasKernel(const float* input, const std::uint16_t* bias,
                           std::uint16_t* output, std::uint32_t cols,
                           std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    output[i] = F2B(input[i] + B2F(bias[i % cols]));
  }
}

// Row LayerNorm(eps 1e-6, affine) over bf16 rows of `cols` elements.
__global__ void LayerNormKernel(const std::uint16_t* input,
                                std::uint16_t* output,
                                const std::uint16_t* weight,
                                const std::uint16_t* bias, std::uint32_t cols) {
  __shared__ float scratch[256];
  const std::size_t offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float mean = 0.0F;
  for (std::uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
    mean += B2F(input[offset + c]);
  }
  scratch[threadIdx.x] = mean;
  __syncthreads();
  for (unsigned stride = blockDim.x / 2U; stride != 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      scratch[threadIdx.x] += scratch[threadIdx.x + stride];
    }
    __syncthreads();
  }
  mean = scratch[0] / static_cast<float>(cols);
  __syncthreads();
  float square = 0.0F;
  for (std::uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = B2F(input[offset + c]) - mean;
    square += v * v;
  }
  scratch[threadIdx.x] = square;
  __syncthreads();
  for (unsigned stride = blockDim.x / 2U; stride != 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      scratch[threadIdx.x] += scratch[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inverse =
      rsqrtf(scratch[0] / static_cast<float>(cols) + kNormEpsilon);
  __syncthreads();
  for (std::uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
    float v = (B2F(input[offset + c]) - mean) * inverse;
    v *= B2F(weight[c]);
    v += B2F(bias[c]);
    output[offset + c] = F2B(v);
  }
}

__global__ void AddKernel(const std::uint16_t* left, const std::uint16_t* right,
                          std::uint16_t* output, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    output[i] = F2B(B2F(left[i]) + B2F(right[i]));
  }
}

__global__ void GeluKernel(std::uint16_t* data, std::size_t n, bool tanh) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float a = B2F(data[i]);
  const float value = tanh ? 0.5F * a *
                                 (1.0F + tanhf(0.7978845608028654F *
                                               (a + 0.044715F * a * a * a)))
                           : 0.5F * a * (1.0F + erff(a * 0.7071067811865475F));
  data[i] = F2B(value);
}

// Vision RoPE (transformers apply_rotary_pos_emb_vision, half-split layout,
// frequencies interleaved cos/sin per (token, pair) with pair < 36; the
// table already encodes the recomposed h|w|h|w duplication).
__global__ void RotaryKernel(std::uint16_t* data, std::uint32_t rows,
                             std::uint32_t row_stride, std::uint32_t base_col,
                             const float* frequencies) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t pair = threadIdx.x;
  if (row >= rows || head >= kHeads || pair >= kHalf) {
    return;
  }
  const std::size_t line =
      static_cast<std::size_t>(row) * row_stride + base_col;
  const std::size_t left = line + head * kHeadDim + pair;
  const std::size_t right = left + kHalf;
  const float cosine =
      frequencies[(static_cast<std::size_t>(row) * kHalf + pair) * 2U];
  const float sine =
      frequencies[(static_cast<std::size_t>(row) * kHalf + pair) * 2U + 1U];
  const float a = B2F(data[left]);
  const float b = B2F(data[right]);
  data[left] = F2B(a * cosine - b * sine);
  data[right] = F2B(b * cosine + a * sine);
}

// Learned absolute position embedding: bilinear interpolation of the 48x48
// bf16 table onto the (height, width) patch grid, accumulated in fp32 with
// one final bf16 conversion (transformers 5.17 parity as mirrored by the
// sibling port). Token order is merge-block-major.
__global__ void PositionKernel(const std::uint16_t* input,
                               const std::uint16_t* table,
                               std::uint16_t* output, std::uint32_t height,
                               std::uint32_t width) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(height) * width * kHidden) {
    return;
  }
  const std::uint32_t token = static_cast<std::uint32_t>(i / kHidden);
  const std::uint32_t c = static_cast<std::uint32_t>(i % kHidden);
  const std::uint32_t py = (token / 4U / (width / 2U)) * 2U + (token / 2U) % 2U;
  const std::uint32_t px = ((token / 4U) % (width / 2U)) * 2U + token % 2U;
  const float fy =
      static_cast<float>(py) * 47.0F / static_cast<float>(height - 1U);
  const float fx =
      static_cast<float>(px) * 47.0F / static_cast<float>(width - 1U);
  const int y0 = static_cast<int>(fy);
  const int x0 = static_cast<int>(fx);
  const int y1 = min(y0 + 1, 47);
  const int x1 = min(x0 + 1, 47);
  const float dy = fy - static_cast<float>(y0);
  const float dx = fx - static_cast<float>(x0);
  const float p0 =
      B2F(table[(static_cast<std::size_t>(y0) * 48U + x0) * kHidden + c]) *
      ((1.0F - dy) * (1.0F - dx));
  const float p1 =
      B2F(table[(static_cast<std::size_t>(y0) * 48U + x1) * kHidden + c]) *
      ((1.0F - dy) * dx);
  const float p2 =
      B2F(table[(static_cast<std::size_t>(y1) * 48U + x0) * kHidden + c]) *
      (dy * (1.0F - dx));
  const float p3 =
      B2F(table[(static_cast<std::size_t>(y1) * 48U + x1) * kHidden + c]) *
      (dy * dx);
  output[i] = F2B(B2F(input[i]) + RoundB(p0 + p1 + p2 + p3));
}

// token-major [rows][heads*dim] <-> head-major [heads][rows][dim]
__global__ void HeadLayoutKernel(const std::uint16_t* input,
                                 std::uint16_t* output, std::uint32_t rows,
                                 std::uint32_t row_stride) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(rows) * kHeads * kHeadDim) {
    return;
  }
  const std::uint32_t row = static_cast<std::uint32_t>(i / (kHeads * kHeadDim));
  const std::uint32_t rest =
      static_cast<std::uint32_t>(i % (kHeads * kHeadDim));
  const std::uint32_t head = rest / kHeadDim;
  const std::uint32_t d = rest % kHeadDim;
  output[static_cast<std::size_t>(head) * rows * kHeadDim +
         static_cast<std::size_t>(row) * kHeadDim + d] =
      input[static_cast<std::size_t>(row) * row_stride + rest];
}

// Attention tile output: head-major f32 tile [heads][count][dim] for query
// rows [start, start+count) -> bf16 token-major rows of [rows][heads*dim].
__global__ void TileOutKernel(const float* tile, std::uint16_t* destination,
                              std::uint32_t rows_total, std::uint32_t start,
                              std::uint32_t count) {
  (void)rows_total;
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(count) * kHeads * kHeadDim) {
    return;
  }
  const std::uint32_t head = static_cast<std::uint32_t>(i / (count * kHeadDim));
  const std::uint32_t rest = static_cast<std::uint32_t>(i % (count * kHeadDim));
  const std::uint32_t row = rest / kHeadDim;
  const std::uint32_t d = rest % kHeadDim;
  destination[(static_cast<std::size_t>(start + row) * kHeads + head) *
                  kHeadDim +
              d] = F2B(tile[i]);
}

// Row-parallel softmax over f32 score rows with the 1/sqrt(dim) scale baked
// in. Rows live in a [heads][tile][rows_total] score buffer; blockIdx.x
// enumerates head-major (head * count + local_query_row).
__global__ void SoftmaxKernel(const float* scores, float* probabilities,
                              std::uint32_t columns, std::uint32_t count,
                              std::uint32_t tile, float scale) {
  __shared__ float scratch[256];
  const std::uint32_t head = blockIdx.x / count;
  const std::uint32_t local = blockIdx.x % count;
  const std::size_t offset =
      (static_cast<std::size_t>(head) * tile + local) * columns;
  float maximum = -INFINITY;
  for (std::uint32_t i = threadIdx.x; i < columns; i += blockDim.x) {
    maximum = fmaxf(maximum, scores[offset + i] * scale);
  }
  scratch[threadIdx.x] = maximum;
  __syncthreads();
  for (unsigned stride = blockDim.x / 2U; stride != 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      scratch[threadIdx.x] =
          fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  maximum = scratch[0];
  __syncthreads();
  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < columns; i += blockDim.x) {
    sum += expf(scores[offset + i] * scale - maximum);
  }
  scratch[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned stride = blockDim.x / 2U; stride != 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      scratch[threadIdx.x] += scratch[threadIdx.x + stride];
    }
    __syncthreads();
  }
  sum = scratch[0];
  __syncthreads();
  for (std::uint32_t i = threadIdx.x; i < columns; i += blockDim.x) {
    probabilities[offset + i] =
        expf(scores[offset + i] * scale - maximum) / sum;
  }
}

constexpr unsigned kThreads = 256U;

inline dim3 Grid(std::size_t elements) {
  return dim3(
      static_cast<std::uint32_t>((elements + kThreads - 1U) / kThreads));
}
}  // namespace vt

}  // namespace
}  // namespace gufo::minimax_h3

#endif  // ENGINE_ENABLE_HIP
