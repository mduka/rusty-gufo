// rusty-gufo: Gufo v0.40.0's src/models/minimax_h3/video_vae_encoder.hip,
// trimmed to whole line ranges, each verbatim: lines 1-152 (includes,
// helpers, AddBiasKernel and its LaunchAddBias), 275 (the end of the
// anonymous namespace) and 918-920 (the end of the namespace and of the
// ENGINE_ENABLE_HIP block). The host code between them (weights, tiles,
// EncodeKeyframeLatent) is Rust (src/models/minimax_h3/src
// /video_vae_encoder.rs); kernels/adapters_vae_encoder.hip includes this
// file once, which compiles video_vae_encoder_ops.hip.hpp's kernels in
// the same translation unit as Gufo's.

// Model-private VisualVAE encoder device graph (issue #177 keyframe
// conditioning). Single-frame (T=1) semantics: the causal 3x3x3 convolutions
// of EncoderFCN3D collapse onto their last temporal tap (conv.py
// _apply_temporal_padding prepends kernel_t-1 zero frames, so only tap index
// 2 sees data) with reflect-padded 2-D im2col + F32 GEMM. GroupNorm
// (32 groups, eps 1e-6, affine) stays per-plane exactly as
// norm.py:get_group_norm_3d with use_t_isolated_gn=true; Downsample3D
// pre-pads right/bottom only (F.pad (0,1,0,1) reflect) before a stride-2 k3
// conv with no conv-side spatial padding. Activations are position-major
// (NHWC) between kernels; only the public boundaries are planar CHW. Nothing
// here is shared with any other model.

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gufo/ext/experimental/rocblas_gemm.hpp>
#include "src/models/minimax_h3/runtime.hpp"
#include "src/models/minimax_h3/video_vae_encoder.hpp"
#include "src/models/minimax_h3/video_vae_encoder_ops.hip.hpp"

#if defined(ENGINE_ENABLE_HIP)

namespace gufo::minimax_h3 {
namespace {

namespace enc_ops = video_vae_encoder_ops;

void EncSetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool IsCancelled(const CancellationToken* cancellation) {
  return cancellation != nullptr && cancellation->IsCancelled();
}

bool EncCheckLaunch(std::string_view phase, std::string* error) {
  const hipError_t status = hipGetLastError();
  if (status == hipSuccess) {
    return true;
  }
  EncSetError(error, std::string("MiniMax H3 VisualVAE encoder ") +
                         std::string(phase) + " launch: " +
                         hipGetErrorString(status));
  return false;
}

bool EncSync(hipStream_t stream, std::string_view phase, std::string* error) {
  const hipError_t status = hipStreamSynchronize(stream);
  if (status == hipSuccess) {
    return true;
  }
  EncSetError(error, std::string("MiniMax H3 VisualVAE encoder ") +
                         std::string(phase) + " synchronize: " +
                         hipGetErrorString(status));
  return false;
}

class EncDeviceBuffer {
public:
  EncDeviceBuffer() = default;
  ~EncDeviceBuffer() { Reset(); }
  EncDeviceBuffer(const EncDeviceBuffer&) = delete;
  EncDeviceBuffer& operator=(const EncDeviceBuffer&) = delete;
  EncDeviceBuffer(EncDeviceBuffer&& other) noexcept
      : data_(other.data_), bytes_(other.bytes_) {
    other.data_ = nullptr;
    other.bytes_ = 0;
  }
  EncDeviceBuffer& operator=(EncDeviceBuffer&& other) noexcept {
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
      EncSetError(error, std::string("allocate MiniMax H3 VisualVAE encoder "
                                     "buffer: ") +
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

  template <typename T>
  [[nodiscard]] T* As() noexcept {
    return static_cast<T*>(data_);
  }
  template <typename T>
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

// Bias broadcast-add over a position-major output: out[p][c] += bias[c].
__global__ void AddBiasKernel(float* output, const float* bias,
                              std::uint32_t batch, std::uint32_t channels) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<std::size_t>(batch) * channels) {
    return;
  }
  output[index] += bias[index % channels];
}

void LaunchAddBias(float* output, const float* bias, std::uint32_t batch,
                   std::uint32_t channels, hipStream_t stream) {
  const std::size_t elements = static_cast<std::size_t>(batch) * channels;
  constexpr std::uint32_t kThreads = 256;
  hipLaunchKernelGGL(AddBiasKernel,
                     dim3(static_cast<std::uint32_t>(
                         (elements + kThreads - 1U) / kThreads)),
                     dim3(kThreads), 0, stream, output, bias, batch, channels);
}
}  // namespace
}  // namespace gufo::minimax_h3

#endif  // ENGINE_ENABLE_HIP
